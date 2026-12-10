library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity seg7_driver is
    port (
        clk     : in  std_logic;
        rst     : in  std_logic;
        sw_mode : in  std_logic;                      -- '0': result, '1': cycles
        result  : in  std_logic_vector(3 downto 0);
        cycles  : in  std_logic_vector(31 downto 0);
        seg     : out std_logic_vector(6 downto 0);   -- active-low
        an      : out std_logic_vector(7 downto 0)    -- active-low
    );
end entity;

architecture rtl of seg7_driver is
    signal refresh_cnt : unsigned(15 downto 0) := (others => '0');
    signal digit_sel   : unsigned(2 downto 0)  := (others => '0');
    signal hex_val     : std_logic_vector(3 downto 0) := (others => '0');
    signal blank       : std_logic := '0';

    function hex_to_seg(h : std_logic_vector(3 downto 0)) return std_logic_vector is
    begin
        case h is
            when "0000" => return "0000001";  -- 0
            when "0001" => return "1001111";  -- 1
            when "0010" => return "0010010";  -- 2
            when "0011" => return "0000110";  -- 3
            when "0100" => return "1001100";  -- 4
            when "0101" => return "0100100";  -- 5
            when "0110" => return "0100000";  -- 6
            when "0111" => return "0001111";  -- 7
            when "1000" => return "0000000";  -- 8
            when "1001" => return "0000100";  -- 9
            when "1010" => return "0001000";  -- A
            when "1011" => return "1100000";  -- b
            when "1100" => return "0110001";  -- C
            when "1101" => return "1000010";  -- d
            when "1110" => return "0110000";  -- E
            when "1111" => return "0111000";  -- F
            when others => return "1111111";
        end case;
    end function;
begin
    -- refresh timing: 65536 cycles (~655 us @100 MHz) per digit => ~190 Hz full scan
    process(clk)
    begin
        if rising_edge(clk) then
            if rst = '1' then
                refresh_cnt <= (others => '0');
                digit_sel   <= (others => '0');
            else
                refresh_cnt <= refresh_cnt + 1;
                if refresh_cnt = X"FFFF" then
                    digit_sel <= digit_sel + 1;
                end if;
            end if;
        end if;
    end process;

    -- anode select (one-hot, active-low)
    process(digit_sel)
        variable an_tmp : std_logic_vector(7 downto 0);
    begin
        an_tmp := (others => '1');
        an_tmp(to_integer(digit_sel)) := '0';
        an <= an_tmp;
    end process;

    -- content selection
    process(digit_sel, sw_mode, result, cycles)
    begin
        if sw_mode = '0' then
            if digit_sel = 0 then
                hex_val <= result;
                blank   <= '0';
            else
                hex_val <= (others => '0');
                blank   <= '1';
            end if;
        else
            blank <= '0';
            case to_integer(digit_sel) is
                when 0 => hex_val <= cycles( 3 downto  0);
                when 1 => hex_val <= cycles( 7 downto  4);
                when 2 => hex_val <= cycles(11 downto  8);
                when 3 => hex_val <= cycles(15 downto 12);
                when 4 => hex_val <= cycles(19 downto 16);
                when 5 => hex_val <= cycles(23 downto 20);
                when 6 => hex_val <= cycles(27 downto 24);
                when 7 => hex_val <= cycles(31 downto 28);
                when others => hex_val <= (others => '0');
            end case;
        end if;
    end process;

    seg <= "1111111" when blank = '1' else hex_to_seg(hex_val);
end architecture;