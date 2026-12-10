library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use std.textio.all;

-- System-level testbench (needs VHDL-2008). Sends every test image over the UART and checks
-- the ASCII digit that comes back, the one-hot LEDs, and the BTNC re-run.
entity tb_top is
    generic (NIMG : integer := 10);
end entity;

architecture sim of tb_top is
    constant CLK_FREQ  : integer := 100_000_000;
    constant BAUD_RATE : integer := 10_000_000;   -- fast baud for simulation (10 clocks per bit)
    constant BIT_TIME  : time    := 100 ns;

    signal clk       : std_logic := '0';
    signal rst_btn   : std_logic := '1';
    signal rerun_btn : std_logic := '0';
    signal sw_mode   : std_logic := '0';
    signal uart_rx   : std_logic := '1';
    signal uart_tx   : std_logic;
    signal led       : std_logic_vector(9 downto 0);
    signal seg       : std_logic_vector(6 downto 0);
    signal dp        : std_logic;
    signal an        : std_logic_vector(7 downto 0);

    type byte_arr_t is array (natural range <>) of std_logic_vector(7 downto 0);
    signal imgs    : byte_arr_t(0 to NIMG*784-1) := (others => (others => '0'));
    signal exp_pred: integer_vector(0 to NIMG-1) := (others => 0);
    signal loaded  : boolean := false;

    procedure uart_send_byte(signal tx : out std_logic; constant b : std_logic_vector(7 downto 0)) is
    begin
        tx <= '0';  wait for BIT_TIME;
        for i in 0 to 7 loop
            tx <= b(i);  wait for BIT_TIME;
        end loop;
        tx <= '1';  wait for BIT_TIME;
    end procedure;

    procedure uart_recv_byte(signal rx : in std_logic; variable b : out std_logic_vector(7 downto 0)) is
    begin
        wait until rx = '0';
        wait for BIT_TIME/2;
        for i in 0 to 7 loop
            wait for BIT_TIME;
            b(i) := rx;
        end loop;
        wait for BIT_TIME;   -- stop bit
    end procedure;
begin
    clk <= not clk after 5 ns;

    u_top : entity work.top
        generic map (CLK_FREQ => CLK_FREQ, BAUD_RATE => BAUD_RATE)
        port map (clk => clk, rst_btn => rst_btn, rerun_btn => rerun_btn,
                  sw_mode => sw_mode, uart_rx => uart_rx, uart_tx => uart_tx,
                  led => led, seg => seg, dp => dp, an => an);

    process
        file f_img  : text open read_mode is "test_vectors/tv_images.txt";
        file f_pred : text open read_mode is "test_vectors/tv_pred.txt";
        variable l : line;
        variable v : integer;
    begin
        for k in 0 to NIMG*784-1 loop
            readline(f_img, l);  read(l, v);
            imgs(k) <= std_logic_vector(to_unsigned(v, 8));
        end loop;
        for k in 0 to NIMG-1 loop
            readline(f_pred, l);  read(l, v);
            exp_pred(k) <= v;
        end loop;
        loaded <= true;
        wait;
    end process;

    process
        variable b      : std_logic_vector(7 downto 0);
        variable errs   : integer := 0;
        variable e      : integer;
    begin
        wait until loaded;
        wait for 50 ns;
        rst_btn <= '0';
        wait for 200 ns;                    -- let the synchronised reset release

        for k in 0 to NIMG-1 loop
            e := exp_pred(k);
            for p in 0 to 783 loop
                uart_send_byte(uart_rx, imgs(k*784 + p));
            end loop;
            uart_recv_byte(uart_tx, b);
            wait for 20 ns;

            if to_integer(unsigned(b)) = 16#30# + e then
                report "img " & integer'image(k) & ": UART reply '" &
                       character'val(to_integer(unsigned(b))) & "' OK" severity note;
            else
                errs := errs + 1;
                report "img " & integer'image(k) & ": UART reply 0x" & to_hstring(b) &
                       " expected digit " & integer'image(e) severity error;
            end if;
            if led /= std_logic_vector(to_unsigned(2**e, 10)) then
                errs := errs + 1;
                report "img " & integer'image(k) & ": LED mismatch " & to_string(led) severity error;
            end if;
        end loop;

        -- BTNC re-run on the last stored image: expect the same reply again
        e := exp_pred(NIMG-1);
        rerun_btn <= '1';  wait for 300 ns;  rerun_btn <= '0';
        uart_recv_byte(uart_tx, b);
        if to_integer(unsigned(b)) = 16#30# + e then
            report "BTNC re-run: reply OK" severity note;
        else
            errs := errs + 1;
            report "BTNC re-run: reply 0x" & to_hstring(b) & " expected digit " & integer'image(e) severity error;
        end if;

        if errs = 0 then
            report "=== tb_top PASS: " & integer'image(NIMG) & " images over UART + re-run ===" severity note;
        else
            report "=== tb_top FAIL: " & integer'image(errs) & " errors ===" severity error;
        end if;
        std.env.stop;
    end process;
end architecture;
