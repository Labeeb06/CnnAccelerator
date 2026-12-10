library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;
use work.dense_weights_pkg.all;

entity dense_rom is
    port (
        clk  : in  std_logic;
        addr : in  std_logic_vector(12 downto 0);  -- 0..6759
        data : out std_logic_vector(7 downto 0)
    );
end entity;

architecture rtl of dense_rom is
begin
    process(clk)
    begin
        if rising_edge(clk) then
            data <= DENSE_W(to_integer(unsigned(addr)));
        end if;
    end process;
end architecture;