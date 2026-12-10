library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity uart_rx is
    generic (
        CLK_FREQ  : integer := 100_000_000;
        BAUD_RATE : integer := 115_200
    );
    port (
        clk   : in  std_logic;
        rst   : in  std_logic;
        rx    : in  std_logic;
        data  : out std_logic_vector(7 downto 0);
        valid : out std_logic
    );
end entity;

architecture rtl of uart_rx is
    constant DIV      : integer := CLK_FREQ / BAUD_RATE;
    constant HALF_DIV : integer := DIV / 2;

    type state_t is (IDLE, START_ST, DATA_ST, STOP_ST);
    signal state : state_t := IDLE;

    signal rx_sync  : std_logic_vector(1 downto 0) := (others => '1');
    signal clk_cnt  : integer range 0 to DIV-1 := 0;
    signal bit_idx  : integer range 0 to 7 := 0;
    signal shift_reg: std_logic_vector(7 downto 0) := (others => '0');
    signal data_reg : std_logic_vector(7 downto 0) := (others => '0');
    signal valid_reg: std_logic := '0';
begin
    -- 2-FF synchroniser for the incoming asynchronous RX line
    process(clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                rx_sync <= (others => '1');
            else
                rx_sync <= rx_sync(0) & rx;
            end if;
        end if;
    end process;

    process(clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                state     <= IDLE;
                clk_cnt   <= 0;
                bit_idx   <= 0;
                valid_reg <= '0';
            else
                valid_reg <= '0';
                case state is
                    when IDLE =>
                        clk_cnt <= 0;
                        bit_idx <= 0;
                        if rx_sync(1) = '0' then
                            state <= START_ST;
                        end if;

                    when START_ST =>
                        -- sample at mid-bit to confirm it is a real start
                        if clk_cnt = HALF_DIV then
                            clk_cnt <= 0;
                            if rx_sync(1) = '0' then
                                state <= DATA_ST;
                            else
                                state <= IDLE;   -- false start
                            end if;
                        else
                            clk_cnt <= clk_cnt + 1;
                        end if;

                    when DATA_ST =>
                        -- sample at the middle of each data bit
                        if clk_cnt = DIV-1 then
                            clk_cnt <= 0;
                            shift_reg(bit_idx) <= rx_sync(1);  -- LSB-first
                            if bit_idx = 7 then
                                state <= STOP_ST;
                            else
                                bit_idx <= bit_idx + 1;
                            end if;
                        else
                            clk_cnt <= clk_cnt + 1;
                        end if;

                    when STOP_ST =>
                        if clk_cnt = DIV-1 then
                            clk_cnt   <= 0;
                            data_reg  <= shift_reg;
                            valid_reg <= '1';
                            state     <= IDLE;
                        else
                            clk_cnt <= clk_cnt + 1;
                        end if;
                end case;
            end if;
        end if;
    end process;

    data  <= data_reg;
    valid <= valid_reg;
end architecture;