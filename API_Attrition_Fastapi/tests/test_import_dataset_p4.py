"""Tests unitaires de l'import P4 : aucune connexion PostgreSQL réelle.

À copier dans API_Attrition_Fastapi/tests/test_import_dataset_p4.py.
Exécuter depuis API_Attrition_Fastapi avec :
    poetry run python -m pytest tests/test_import_dataset_p4.py -v
"""

import sys
from types import SimpleNamespace

import pandas as pd
import pytest
from pydantic import BaseModel, Field

from scripts import importer_dataset_p4 as import_p4


class SalarieMinimal(BaseModel):
    """Schéma simplifié réservé aux tests des mécanismes d'import."""

    age: int = Field(ge=16, le=100)


def creer_csv(tmp_path, *, ids_eval=(1, 2)):
    """Construit des CSV synthétiques très réduits, sans données RH réelles."""
    pd.DataFrame({
        "id_employee": [1, 2],
        "age": [35, 150],  # La deuxième ligne doit être rejetée.
    }).to_csv(tmp_path / "extrait_sirh.csv", index=False)
    pd.DataFrame({
        "eval_number": [f"E_{identifiant}" for identifiant in ids_eval],
    }).to_csv(tmp_path / "extrait_eval.csv", index=False)
    pd.DataFrame({
        "code_sondage": [1, 2],
    }).to_csv(tmp_path / "extrait_sondage.csv", index=False)


def test_import_exclut_un_profil_non_conforme(tmp_path, monkeypatch):
    """Seuls les profils qui passent la validation sont préparés pour l'import."""
    creer_csv(tmp_path)
    monkeypatch.setattr(import_p4, "SalarieEntree", SalarieMinimal)

    profils, exclus, total = import_p4.charger_profils(tmp_path)

    assert total == 2
    assert exclus == [2]
    assert profils == [("P4-ID-1", {"age": 35})]


def test_import_refuse_les_doublons_de_jointure(tmp_path, monkeypatch):
    """Une jointure ambiguë est bloquée, plutôt que de dupliquer des salariés."""
    creer_csv(tmp_path, ids_eval=(1, 1))
    monkeypatch.setattr(import_p4, "SalarieEntree", SalarieMinimal)

    with pytest.raises(pd.errors.MergeError):
        import_p4.charger_profils(tmp_path)


def test_import_est_idempotent_et_preserve_les_profils_demo(monkeypatch):
    """Vérifie les insertions et la clause SQL ON CONFLICT sans vraie base."""
    noms_enregistres = {"profil_synthetique_1"}

    class CurseurFictif:
        rowcount = 0

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def execute(self, requete, parametres):
            assert "INSERT INTO salaries_test" in requete
            assert "ON CONFLICT (nom_profil) DO NOTHING" in requete
            nom_profil, _donnees = parametres
            self.rowcount = 0 if nom_profil in noms_enregistres else 1
            noms_enregistres.add(nom_profil)

    class ConnexionFictive:
        info = SimpleNamespace(dbname="attrition_rh")

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def cursor(self):
            return CurseurFictif()

    monkeypatch.setattr(import_p4, "ouvrir_connexion", ConnexionFictive)
    profils = [("P4-ID-1", {"age": 35}), ("P4-ID-3", {"age": 40})]

    assert import_p4.importer(profils) == (2, 0)
    assert import_p4.importer(profils) == (0, 2)
    assert "profil_synthetique_1" in noms_enregistres
    assert len(noms_enregistres) == 3


def test_import_refuse_une_autre_base(monkeypatch):
    """Le garde-fou refuse toute base différente de attrition_rh."""
    class ConnexionFictive:
        info = SimpleNamespace(dbname="attrition_rh_test")

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

    monkeypatch.setattr(import_p4, "ouvrir_connexion", ConnexionFictive)

    with pytest.raises(ValueError, match="Base inattendue"):
        import_p4.importer([("P4-ID-1", {"age": 35})])


def test_import_interrompu_si_effectifs_differents(monkeypatch):
    """Une modification inattendue des effectifs bloque l'option --apply."""
    monkeypatch.setattr(import_p4, "charger_profils", lambda _dossier: (
        [("P4-ID-1", {"age": 35})], [2], 2
    ))

    def import_interdit(_profils):
        pytest.fail("La base ne doit pas être modifiée si les effectifs divergent")

    monkeypatch.setattr(import_p4, "importer", import_interdit)
    monkeypatch.setattr(sys, "argv", [
        "importer_dataset_p4", "--data-dir", ".", "--apply"
    ])

    with pytest.raises(SystemExit, match="effectifs diffèrent"):
        import_p4.main()
