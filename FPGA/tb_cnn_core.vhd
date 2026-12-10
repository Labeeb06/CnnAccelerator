library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;

-- Self-checking testbench for cnn_core (needs VHDL-2008: integer_vector, std.env).
-- Compares the pool RAM writes and the predicted class against the Python golden vectors.
entity tb_cnn_core is
    generic (NIMG : integer := 10);
end entity;

architecture sim of tb_cnn_core is
    constant NPIX  : integer := 784;
    constant NPOOL : integer := 676;

    signal clk      : std_logic := '0';
    signal rst      : std_logic := '1';
    signal start    : std_logic := '0';
    signal img_addr : std_logic_vector(9 downto 0);
    signal img_data : std_logic_vector(7 downto 0);
    signal busy     : std_logic;
    signal done     : std_logic;
    signal result   : std_logic_vector(3 downto 0);
    signal cycles   : std_logic_vector(31 downto 0);

    -- debug taps on the pool RAM write port
    signal dbg_we    : std_logic;
    signal dbg_addr  : std_logic_vector(9 downto 0);
    signal dbg_wdata : std_logic_vector(7 downto 0);

    type byte_arr_t is array (natural range <>) of std_logic_vector(7 downto 0);
    signal all_imgs : byte_arr_t(0 to NIMG*NPIX-1)  := (others => (others => '0'));
    signal tv_pool  : byte_arr_t(0 to NIMG*NPOOL-1) := (others => (others => '0'));
    signal tv_pred  : integer_vector(0 to NIMG-1)   := (others => 0);
    signal loaded   : boolean := false;

    signal img_idx  : integer := 0;

    -- captured pool writes; cleared by pulsing cap_clr (single process owns cap_pool)
    signal cap_pool : byte_arr_t(0 to NPOOL-1) := (others => (others => '1'));
    signal cap_clr  : std_logic := '0';
begin
    clk <= not clk after 5 ns;   -- 100 MHz

    -- synchronous image memory model (1-cycle latency, same as simple_ram)
    process(clk)
    begin
        if rising_edge(clk) then
            img_data <= all_imgs(img_idx*NPIX + to_integer(unsigned(img_addr)));
        end if;
    end process;

    -- capture pool writes
    process(clk)
    begin
        if rising_edge(clk) then
            if cap_clr = '1' then
                cap_pool <= (others => (others => '1'));
            elsif dbg_we = '1' then
                cap_pool(to_integer(unsigned(dbg_addr))) <= dbg_wdata;
            end if;
        end if;
    end process;

    u_dut : entity work.cnn_core
        port map (clk => clk, rst => rst, start => start,
                  img_addr => img_addr, img_data => img_data,
                  busy => busy, done => done, result => result, cycles => cycles,
                  dbg_pool_we => dbg_we, dbg_pool_addr => dbg_addr, dbg_pool_wdata => dbg_wdata);

    -- load test vectors
    process
        file f_img  : text open read_mode is "test_vectors/tv_images.txt";
        file f_pool : text open read_mode is "test_vectors/tv_pool.txt";
        file f_pred : text open read_mode is "test_vectors/tv_pred.txt";
        variable l : line;
        variable v : integer;
    begin
        for k in 0 to NIMG*NPIX-1 loop
            readline(f_img, l);  read(l, v);
            all_imgs(k) <= std_logic_vector(to_unsigned(v, 8));
        end loop;
        for k in 0 to NIMG*NPOOL-1 loop
            readline(f_pool, l);  read(l, v);
            tv_pool(k) <= std_logic_vector(to_unsigned(v, 8));
        end loop;
        for k in 0 to NIMG-1 loop
            readline(f_pred, l);  read(l, v);
            tv_pred(k) <= v;
        end loop;
        loaded <= true;
        wait;
    end process;

    -- stimulus and checking
    process
        variable n_pool_errs : integer;
        variable total_errs  : integer := 0;
    begin
        wait until loaded;
        wait for 30 ns;
        rst <= '0';
        wait until falling_edge(clk);

        for k in 0 to NIMG-1 loop
            img_idx <= k;
            cap_clr <= '1';
            wait until falling_edge(clk);
            wait until falling_edge(clk);
            cap_clr <= '0';

            start <= '1';
            wait until falling_edge(clk);
            start <= '0';

            wait until done = '1';
            wait until falling_edge(clk);

            n_pool_errs := 0;
            for j in 0 to NPOOL-1 loop
                if cap_pool(j) /= tv_pool(k*NPOOL + j) then
                    if n_pool_errs < 5 then
                        report "FAIL img " & integer'image(k) & " pool[" & integer'image(j) &
                               "] = " & to_string(cap_pool(j)) &
                               " expected " & integer'image(to_integer(unsigned(tv_pool(k*NPOOL+j))))
                            severity error;
                    end if;
                    n_pool_errs := n_pool_errs + 1;
                end if;
            end loop;
            total_errs := total_errs + n_pool_errs;
            if n_pool_errs = 0 then
                report "img " & integer'image(k) & ": pool OK (676/676)" severity note;
            else
                report "img " & integer'image(k) & ": " & integer'image(n_pool_errs) &
                       " pool mismatches" severity error;
            end if;

            if result /= std_logic_vector(to_unsigned(tv_pred(k), 4)) then
                total_errs := total_errs + 1;
                report "FAIL img " & integer'image(k) & " pred = " &
                       integer'image(to_integer(unsigned(result))) &
                       " expected " & integer'image(tv_pred(k)) severity error;
            else
                report "img " & integer'image(k) & ": pred OK (" & integer'image(tv_pred(k)) &
                       "), cycles = " & integer'image(to_integer(unsigned(cycles))) severity note;
            end if;
        end loop;

        if total_errs = 0 then
            report "=== tb_cnn_core PASS: " & integer'image(NIMG) & " images ===" severity note;
        else
            report "=== tb_cnn_core FAIL: " & integer'image(total_errs) & " errors ===" severity error;
        end if;
        std.env.stop;
    end process;
end architecture;
