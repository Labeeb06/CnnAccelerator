library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity simple_ram is
    generic (
        AW    : integer := 10;
        DW    : integer := 8;
        DEPTH : integer := 1024
    );
    port (
        clk   : in  std_logic;
        we    : in  std_logic;
        addr  : in  std_logic_vector(AW-1 downto 0);
        wdata : in  std_logic_vector(DW-1 downto 0);
        rdata : out std_logic_vector(DW-1 downto 0)
    );
end entity;

architecture rtl of simple_ram is
    type mem_t is array (0 to DEPTH-1) of std_logic_vector(DW-1 downto 0);
    signal mem : mem_t := (others => (others => '0'));
begin
    process(clk)
    begin
        if rising_edge(clk) then
            if we = '1' then
                mem(to_integer(unsigned(addr))) <= wdata;
            end if;
            rdata <= mem(to_integer(unsigned(addr)));
        end if;
    end process;
end architecture;