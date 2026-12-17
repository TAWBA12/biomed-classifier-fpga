
library IEEE;
use IEEE.STD_LOGIC_1164.ALL;

entity classificateur is
    port (
        x1 : in integer;
        x2 : in integer;
        x3 : in integer;
        x4 : in integer;
        x5 : in integer;

        z_score : out integer;
        prediction : out std_logic
    );
end entity classificateur;

architecture comportementale of classificateur is

    signal score_internal : integer;

begin

    -- Calcul du score de la regression logistique
    score_internal <=
        x1 * 2307
      + x2 * 1384
      + x3 * 1649
      + x4 * 363
      + x5 * 1908
      - 9911076;

    z_score <= score_internal;

    -- 0 = Benin, 1 = Malin
    prediction <= '1' when score_internal >= 0 else '0';

end architecture comportementale;
