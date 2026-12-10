library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity uart_tx is
    generic (
        CLK_FREQ  : integer := 100_000_000;
        BAUD_RATE : integer := 115_200
    );
    port (
        clk   : in  std_logic;
        rst   : in  std_logic;
        data  : in  std_logic_vector(7 downto 0);
        send  : in  std_logic;
        tx    : out std_logic;
        busy  : out std_logic
    );
end entity;

architecture rtl of uart_tx is
    constant DIV : integer := CLK_FREQ / BAUD_RATE;

    type state_t is (IDLE, START_ST, DATA_ST, STOP_ST);
    signal state    : state_t := IDLE;
    signal clk_cnt  : integer range 0 to DIV-1 := 0;
    signal bit_idx  : integer range 0 to 7 := 0;
    signal shift_reg: std_logic_vector(7 downto 0) := (others => '0');
    signal tx_reg   : std_logic := '1';
    signal busy_reg : std_logic := '0';
begin
    process(clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                state     <= IDLE;
                clk_cnt   <= 0;
                tx_reg    <= '1';
                busy_reg  <= '0';
            else
                case state is
                    when IDLE =>
                        tx_reg   <= '1';
                        busy_reg <= '0';
                        clk_cnt  <= 0;
                        bit_idx  <= 0;
                        if send = '1' then
                            shift_reg <= data;
                            state     <= START_ST;
                            busy_reg  <= '1';
                        end if;

                    when START_ST =>
                        tx_reg <= '0';
                        if clk_cnt = DIV-1 then
                            clk_cnt <= 0;
                            state   <= DATA_ST;
                        else
                            clk_cnt <= clk_cnt + 1;
                        end if;

                    when DATA_ST =>
                        tx_reg <= shift_reg(0);
                        if clk_cnt = DIV-1 then
                            clk_cnt   <= 0;
                            shift_reg <= '1' & shift_reg(7 downto 1);
                            if bit_idx = 7 then
                                state <= STOP_ST;
                            else
                                bit_idx <= bit_idx + 1;
                            end if;
                        else
                            clk_cnt <= clk_cnt + 1;
                        end if;

                    when STOP_ST =>
                        tx_reg <= '1';
                        if clk_cnt = DIV-1 then
                            state    <= IDLE;
                            busy_reg <= '0';
                        else
                            clk_cnt <= clk_cnt + 1;
                        end if;
                end case;
            end if;
        end if;
    end process;

    tx   <= tx_reg;
    busy <= busy_reg;
end architecture;