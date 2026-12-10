library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity top is
    generic (
        CLK_FREQ  : integer := 100_000_000;
        BAUD_RATE : integer := 115_200
    );
    port (
        clk       : in  std_logic;
        rst_btn   : in  std_logic;                     -- BTNR, active high
        rerun_btn : in  std_logic;                     -- BTNC, active high
        sw_mode   : in  std_logic;                     -- SW0
        uart_rx   : in  std_logic;
        uart_tx   : out std_logic;
        led       : out std_logic_vector(9 downto 0);
        seg       : out std_logic_vector(6 downto 0);
        dp        : out std_logic;                     -- decimal point, active low (kept off)
        an        : out std_logic_vector(7 downto 0)
    );
end entity;

architecture rtl of top is
    -- synchronised button inputs
    signal rst          : std_logic;
    signal rst_sync     : std_logic_vector(1 downto 0) := (others => '1');
    signal rerun_sync   : std_logic_vector(2 downto 0) := (others => '0');
    signal rerun_pulse  : std_logic;

    -- UART
    signal rx_data  : std_logic_vector(7 downto 0);
    signal rx_valid : std_logic;
    signal tx_data  : std_logic_vector(7 downto 0);
    signal tx_send  : std_logic;

    -- image RAM arbitration
    signal img_ram_addr  : std_logic_vector(9 downto 0);
    signal img_ram_we    : std_logic;
    signal img_ram_wdata : std_logic_vector(7 downto 0);
    signal img_ram_rdata : std_logic_vector(7 downto 0);

    signal uart_wr_ptr     : unsigned(9 downto 0) := (others => '0');
    signal uart_wr_en      : std_logic := '0';
    signal uart_wr_addr    : std_logic_vector(9 downto 0) := (others => '0');
    signal uart_wr_wdata   : std_logic_vector(7 downto 0) := (others => '0');
    signal core_start      : std_logic := '0';

    -- core
    signal core_img_addr : std_logic_vector(9 downto 0);
    signal core_busy     : std_logic;
    signal core_done     : std_logic;
    signal core_done_d   : std_logic := '0';
    signal core_result   : std_logic_vector(3 downto 0);
    signal core_cycles   : std_logic_vector(31 downto 0);
begin

    -- 2-FF synchronisers for the asynchronous push buttons.
    -- rst_sync starts at "11" so the design is in reset right after configuration.
    process(clk)
    begin
        if rising_edge(clk) then
            rst_sync   <= rst_sync(0) & rst_btn;
            rerun_sync <= rerun_sync(1 downto 0) & rerun_btn;
        end if;
    end process;
    rst         <= rst_sync(1);
    rerun_pulse <= rerun_sync(1) and not rerun_sync(2);   -- one clock per button press

    dp <= '1';   -- decimal point off

    -- UART RX
    u_rx : entity work.uart_rx
        generic map (CLK_FREQ => CLK_FREQ, BAUD_RATE => BAUD_RATE)
        port map (clk => clk, rst => rst, rx => uart_rx,
                  data => rx_data, valid => rx_valid);

    -- UART TX
    u_tx : entity work.uart_tx
        generic map (CLK_FREQ => CLK_FREQ, BAUD_RATE => BAUD_RATE)
        port map (clk => clk, rst => rst, data => tx_data,
                  send => tx_send, tx => uart_tx, busy => open);

    -- image RAM (shared)
    u_img_ram : entity work.simple_ram
        generic map (AW => 10, DW => 8, DEPTH => 784)
        port map (clk => clk, we => img_ram_we, addr => img_ram_addr,
                  wdata => img_ram_wdata, rdata => img_ram_rdata);

    -- CNN core
    u_core : entity work.cnn_core
        port map (clk => clk, rst => rst, start => core_start,
                  img_addr => core_img_addr, img_data => img_ram_rdata,
                  busy => core_busy, done => core_done,
                  result => core_result, cycles => core_cycles,
                  dbg_pool_we => open, dbg_pool_addr => open, dbg_pool_wdata => open);

    -- arbitration: core has priority while busy
    img_ram_addr  <= core_img_addr when core_busy = '1' else uart_wr_addr;
    img_ram_we    <= '0'           when core_busy = '1' else uart_wr_en;
    img_ram_wdata <= uart_wr_wdata;

    -- UART write pointer + auto-start on 784th byte
    process(clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                uart_wr_ptr   <= (others => '0');
                uart_wr_en    <= '0';
                uart_wr_addr  <= (others => '0');
                uart_wr_wdata <= (others => '0');
                core_start    <= '0';
            else
                uart_wr_en <= '0';
                core_start <= '0';

                if rx_valid = '1' and core_busy = '0' then
                    uart_wr_en    <= '1';
                    uart_wr_addr  <= std_logic_vector(uart_wr_ptr);
                    uart_wr_wdata <= rx_data;
                    if uart_wr_ptr = to_unsigned(783, 10) then
                        uart_wr_ptr <= (others => '0');
                        core_start  <= '1';   -- 784th byte
                    else
                        uart_wr_ptr <= uart_wr_ptr + 1;
                    end if;
                end if;

                -- BTNC re-run
                if rerun_pulse = '1' and core_busy = '0' then
                    core_start <= '1';
                end if;
            end if;
        end if;
    end process;

    -- UART TX on done rising edge: send ASCII '0'..'9'
    process(clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                core_done_d <= '0';
                tx_send     <= '0';
            else
                core_done_d <= core_done;
                tx_send     <= '0';
                if core_done = '1' and core_done_d = '0' then
                    tx_data <= "0011" & core_result;   -- 0x30 + result
                    tx_send <= '1';
                end if;
            end if;
        end if;
    end process;

    -- LEDs (one-hot of result while done)
    process(core_done, core_result)
    begin
        led <= (others => '0');
        if core_done = '1' and core_result /= "1111" then
            led(to_integer(unsigned(core_result))) <= '1';
        end if;
    end process;

    -- 7-segment
    u_seg7 : entity work.seg7_driver
        port map (clk => clk, rst => rst, sw_mode => sw_mode,
                  result => core_result, cycles => core_cycles,
                  seg => seg, an => an);

end architecture;