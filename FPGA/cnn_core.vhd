library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.cnn_pkg.all;

entity cnn_core is
    port (
        clk      : in  std_logic;
        rst      : in  std_logic;
        start    : in  std_logic;
        img_addr : out std_logic_vector(9 downto 0);
        img_data : in  std_logic_vector(7 downto 0);
        busy     : out std_logic;
        done     : out std_logic;
        result   : out std_logic_vector(3 downto 0);
        cycles   : out std_logic_vector(31 downto 0);
        -- debug taps on the pool RAM write port (leave open in the top level)
        dbg_pool_we    : out std_logic;
        dbg_pool_addr  : out std_logic_vector(9 downto 0);
        dbg_pool_wdata : out std_logic_vector(7 downto 0)
    );
end entity;

architecture rtl of cnn_core is
    constant MININT32 : signed(31 downto 0) := (31 => '1', others => '0');

    type state_t is (
        IDLE,
        CONV_INIT,
        WIN_INIT,
        MAC_ADDR,
        MAC_WAIT,
        MAC_ACC,
        WIN_DONE,
        POOL_WRITE,
        DENSE_INIT,
        D_ADDR,
        D_WAIT,
        D_ACC,
        D_DONE,
        ARGMAX_UPDATE,
        DONE_ST
    );
    signal state : state_t := IDLE;

    -- conv loop counters
    signal f  : integer range 0 to NFILT-1   := 0;
    signal py : integer range 0 to POOL_W-1  := 0;
    signal px : integer range 0 to POOL_W-1  := 0;
    signal dy : integer range 0 to 1 := 0;
    signal dx : integer range 0 to 1 := 0;
    signal ky : integer range 0 to KSIZE-1 := 0;
    signal kx : integer range 0 to KSIZE-1 := 0;

    -- datapath
    signal acc     : signed(31 downto 0) := (others => '0');
    signal max_val : unsigned(7 downto 0) := (others => '0');

    -- dense loop counters
    signal cls : integer range 0 to NCLASS-1 := 0;
    signal i   : integer range 0 to NFLAT-1  := 0;

    -- result tracking
    signal best_logit : signed(31 downto 0) := MININT32;
    signal best_class : integer range 0 to NCLASS-1 := 0;
    signal result_reg : std_logic_vector(3 downto 0) := (others => '0');

    -- counters and outputs
    signal cycle_cnt   : unsigned(31 downto 0) := (others => '0');
    signal busy_reg    : std_logic := '0';
    signal done_reg    : std_logic := '0';
    signal img_addr_reg: std_logic_vector(9 downto 0) := (others => '0');

    -- pool_ram interface (internal)
    signal pool_we    : std_logic := '0';
    signal pool_addr  : std_logic_vector(9 downto 0) := (others => '0');
    signal pool_wdata : std_logic_vector(7 downto 0) := (others => '0');
    signal pool_rdata : std_logic_vector(7 downto 0);

    -- dense_rom interface (internal)
    signal dense_addr : std_logic_vector(12 downto 0) := (others => '0');
    signal dense_data : std_logic_vector(7 downto 0);
begin

    u_pool_ram : entity work.simple_ram
        generic map (AW => 10, DW => 8, DEPTH => NFLAT)
        port map (clk => clk, we => pool_we, addr => pool_addr,
                  wdata => pool_wdata, rdata => pool_rdata);

    u_dense_rom : entity work.dense_rom
        port map (clk => clk, addr => dense_addr, data => dense_data);

    process(clk)
        variable r, c : integer;
        variable v32  : signed(31 downto 0);
        variable v8   : unsigned(7 downto 0);
        variable a10  : integer;
    begin
        if rising_edge(clk) then
            if rst = '1' then
                state        <= IDLE;
                busy_reg     <= '0';
                done_reg     <= '0';
                cycle_cnt    <= (others => '0');
                result_reg   <= (others => '0');
                pool_we      <= '0';
                img_addr_reg <= (others => '0');
                acc          <= (others => '0');
                max_val      <= (others => '0');
                f <= 0; py <= 0; px <= 0; dy <= 0; dx <= 0; ky <= 0; kx <= 0;
                cls <= 0; i <= 0;
                best_logit   <= MININT32;
                best_class   <= 0;
            else
                pool_we <= '0';   -- default; only POOL_WRITE drives it high

                case state is
                    when IDLE =>
                        busy_reg <= '0';
                        if start = '1' then
                            busy_reg  <= '1';
                            done_reg  <= '0';
                            cycle_cnt <= (others => '0');
                            f <= 0; py <= 0; px <= 0;
                            dy <= 0; dx <= 0; ky <= 0; kx <= 0;
                            state <= CONV_INIT;
                        end if;

                    when CONV_INIT =>
                        state <= WIN_INIT;

                    when WIN_INIT =>
                        acc <= to_signed(CONV_B(f), 32);
                        if dy = 0 and dx = 0 then
                            max_val <= (others => '0');   -- new pool cell
                        end if;
                        state <= MAC_ADDR;

                    when MAC_ADDR =>
                        r := 2*py + dy + ky;
                        c := 2*px + dx + kx;
                        a10 := (r * 32) - (r * 4) + c;   -- r*28 + c
                        img_addr_reg <= std_logic_vector(to_unsigned(a10, 10));
                        state <= MAC_WAIT;

                    when MAC_WAIT =>
                        state <= MAC_ACC;

                    when MAC_ACC =>
                        acc <= acc + resize(
                            to_signed(CONV_W(f*9 + ky*KSIZE + kx), 8) *
                            signed(img_data), 32);
                        state <= WIN_DONE;

                    when WIN_DONE =>
                        if kx < KSIZE-1 then
                            kx <= kx + 1;
                            state <= MAC_ADDR;
                        elsif ky < KSIZE-1 then
                            kx <= 0;
                            ky <= ky + 1;
                            state <= MAC_ADDR;
                        else
                            -- requantize + clamp
                            v32 := shift_right(acc, SHIFT1);   -- arithmetic shift (signed)
                            if v32 > 127 then
                                v8 := to_unsigned(127, 8);
                            elsif v32 < 0 then
                                v8 := to_unsigned(0, 8);
                            else
                                v8 := unsigned(v32(7 downto 0));
                            end if;

                            if v8 > max_val then
                                max_val <= v8;
                            end if;

                            -- advance (dy, dx) within the 2x2 pool window
                            ky <= 0; kx <= 0;
                            if dx = 0 then
                                dx <= 1;
                                state <= WIN_INIT;
                            elsif dy = 0 then
                                dx <= 0; dy <= 1;
                                state <= WIN_INIT;
                            else
                                state <= POOL_WRITE;
                            end if;
                        end if;

                    when POOL_WRITE =>
                        pool_we   <= '1';
                        pool_addr <= std_logic_vector(
                            to_unsigned(f*POOL_W*POOL_W + py*POOL_W + px, 10));
                        pool_wdata <= std_logic_vector(max_val);

                        dy <= 0; dx <= 0; ky <= 0; kx <= 0;
                        if px < POOL_W-1 then
                            px <= px + 1;
                            state <= WIN_INIT;
                        elsif py < POOL_W-1 then
                            px <= 0; py <= py + 1;
                            state <= WIN_INIT;
                        elsif f < NFILT-1 then
                            px <= 0; py <= 0; f <= f + 1;
                            state <= WIN_INIT;
                        else
                            state <= DENSE_INIT;
                        end if;

                    when DENSE_INIT =>
                        cls        <= 0;
                        i          <= 0;
                        acc        <= to_signed(DENSE_B(0), 32);
                        best_logit <= MININT32;
                        best_class <= 0;
                        state      <= D_ADDR;

                    when D_ADDR =>
                        dense_addr <= std_logic_vector(to_unsigned(cls*NFLAT + i, 13));
                        pool_addr  <= std_logic_vector(to_unsigned(i, 10));
                        pool_we    <= '0';
                        state      <= D_WAIT;

                    when D_WAIT =>
                        state <= D_ACC;

                    when D_ACC =>
                        acc <= acc + resize(
                            signed(dense_data) * signed(pool_rdata), 32);
                        state <= D_DONE;

                    when D_DONE =>
                        if i < NFLAT-1 then
                            i <= i + 1;
                            state <= D_ADDR;
                        else
                            -- finished current class; update argmax
                            if acc > best_logit then
                                best_logit <= acc;
                                best_class <= cls;
                            end if;
                            if cls < NCLASS-1 then
                                cls <= cls + 1;
                                i   <= 0;
                                acc <= to_signed(DENSE_B(cls+1), 32);
                                state <= D_ADDR;
                            else
                                state <= ARGMAX_UPDATE;
                            end if;
                        end if;

                    when ARGMAX_UPDATE =>
                        result_reg <= std_logic_vector(to_unsigned(best_class, 4));
                        state      <= DONE_ST;

                    when DONE_ST =>
                        busy_reg <= '0';
                        done_reg <= '1';
                        if start = '1' then
                            busy_reg  <= '1';
                            done_reg  <= '0';
                            cycle_cnt <= (others => '0');
                            f <= 0; py <= 0; px <= 0;
                            dy <= 0; dx <= 0; ky <= 0; kx <= 0;
                            state <= CONV_INIT;
                        end if;
                end case;

                if state /= IDLE and state /= DONE_ST then
                    cycle_cnt <= cycle_cnt + 1;
                end if;
            end if;
        end if;
    end process;

    img_addr <= img_addr_reg;
    busy     <= busy_reg;
    done     <= done_reg;
    result   <= result_reg;
    cycles   <= std_logic_vector(cycle_cnt);

    dbg_pool_we    <= pool_we;
    dbg_pool_addr  <= pool_addr;
    dbg_pool_wdata <= pool_wdata;

end architecture;