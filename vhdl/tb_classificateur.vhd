library IEEE;
use IEEE.STD_LOGIC_1164.ALL;
use STD.TEXTIO.ALL;

entity tb_classificateur is
end entity tb_classificateur;

architecture test of tb_classificateur is

    signal x1, x2, x3, x4, x5 : integer := 0;
    signal z_score : integer;
    signal prediction : std_logic;

begin

    -- Circuit a tester
    DUT : entity work.classificateur
        port map (
            x1 => x1,
            x2 => x2,
            x3 => x3,
            x4 => x4,
            x5 => x5,
            z_score => z_score,
            prediction => prediction
        );

    -- Processus de test
    process

        file fichier : text;

        variable ligne : line;

        variable vx1, vx2, vx3, vx4, vx5 : integer;
        variable prediction_attendue : integer;
        variable score_attendu : integer;

        variable nb_tests : integer := 0;
        variable nb_reussis : integer := 0;
        variable nb_echoues : integer := 0;

        variable pred_attendue : std_logic;

    begin

        -- Ouverture du fichier de test
        file_open(fichier, "../results/tests_vhdl.txt", read_mode);

        report "========================================";
        report " DEBUT DE LA VALIDATION VHDL";
        report "========================================";

        -- Lecture des 114 exemples
        while not endfile(fichier) loop

            readline(fichier, ligne);

            read(ligne, vx1);
            read(ligne, vx2);
            read(ligne, vx3);
            read(ligne, vx4);
            read(ligne, vx5);
            read(ligne, prediction_attendue);
            read(ligne, score_attendu);

            -- Application des entrees
            x1 <= vx1;
            x2 <= vx2;
            x3 <= vx3;
            x4 <= vx4;
            x5 <= vx5;

            -- Attendre le calcul du circuit
            wait for 10 ns;

            -- Conversion de la prediction attendue
            if prediction_attendue = 1 then
                pred_attendue := '1';
            else
                pred_attendue := '0';
            end if;

            nb_tests := nb_tests + 1;

            -- Comparaison des resultats
            if (z_score = score_attendu) and
               (prediction = pred_attendue) then

                nb_reussis := nb_reussis + 1;

            else

                nb_echoues := nb_echoues + 1;

                report "ERREUR au test numero " &
                       integer'image(nb_tests);

                report "Score obtenu : " &
                       integer'image(z_score);

                report "Score attendu : " &
                       integer'image(score_attendu);

                report "Prediction obtenue : " &
                       std_logic'image(prediction);

                report "Prediction attendue : " &
                       integer'image(prediction_attendue);

            end if;

        end loop;

        -- Fermeture du fichier
        file_close(fichier);

        -- Affichage du bilan
        report "========================================";
        report " RESULTATS DE LA SIMULATION";
        report "========================================";

        report "Nombre de tests : " &
               integer'image(nb_tests);

        report "Tests reussis : " &
               integer'image(nb_reussis);

        report "Tests echoues : " &
               integer'image(nb_echoues);

        if nb_echoues = 0 and nb_tests = 114 then

            report "VALIDATION VHDL REUSSIE !";

        else

            report "VALIDATION VHDL NON REUSSIE."
                severity warning;

        end if;

        wait;

    end process;

end architecture test;