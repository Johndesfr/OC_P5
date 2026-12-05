"""Importe dans salaries_test les profils P4 conformes au schéma Pydantic.

Exécution depuis API_Attrition_Fastapi :
  poetry run python -m scripts.importer_dataset_p4 --data-dir "CHEMIN_CSV"
  poetry run python -m scripts.importer_dataset_p4 --data-dir "CHEMIN_CSV" --apply

Par défaut : simulation sans connexion SQL. Avec --apply : insertion transactionnelle
et idempotente dans attrition_rh. Les profils non conformes sont exclus et les
champs non requis par le modèle, dont la cible, ne sont pas importés.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from pydantic import ValidationError
from psycopg.types.json import Jsonb

from app.database import ouvrir_connexion
from app.schemas import SalarieEntree

NOMS_CSV = ("extrait_sirh.csv", "extrait_eval.csv", "extrait_sondage.csv")
NOMBRE_ATTENDU = 1470
VALIDES_ATTENDUS = 1459


def charger_profils(data_dir: Path) -> tuple[list[tuple[str, dict]], list[int], int]:
    """Retourne les profils valides, les IDs exclus et le nombre après jointure."""
    chemins = [data_dir / nom for nom in NOMS_CSV]
    manquants = [str(chemin) for chemin in chemins if not chemin.is_file()]
    if manquants:
        raise FileNotFoundError("CSV introuvables : " + ", ".join(manquants))

    sirh, evaluation, sondage = [pd.read_csv(chemin) for chemin in chemins]
    if ("id_employee" not in sirh.columns
        or "eval_number" not in evaluation.columns
        or "code_sondage" not in sondage.columns):
        raise ValueError("Clés de jointure absentes des CSV")

    # Même transformation d'identifiants et mêmes jointures que le notebook P4.
    evaluation = evaluation.copy()
    ids_evaluation = evaluation["eval_number"].astype(str).str.extract(
        r"(\d+)", expand=False
    )
    if ids_evaluation.isna().any():
        raise ValueError("Identifiants eval_number non reconnus")
    evaluation["id_employee"] = ids_evaluation.astype(int)
    sondage = sondage.rename(columns={"code_sondage": "id_employee"})

    central = (
        sirh.merge(evaluation, on="id_employee", how="inner", validate="one_to_one")
        .merge(sondage, on="id_employee", how="inner", validate="one_to_one")
    )
    if not central["id_employee"].is_unique or central["id_employee"].isna().any():
        raise ValueError("Les identifiants salariés ne sont pas uniques ou sont nuls")

    champs_api = list(SalarieEntree.model_fields)
    manquants = sorted(set(champs_api) - set(central.columns))
    if manquants:
        raise ValueError(f"Champs Pydantic absents : {manquants}")

    # Convertit les types numpy en types JSON/Python, exactement comme l'audit.
    lignes = json.loads(
        central[["id_employee", *champs_api]].to_json(
            orient="records", force_ascii=False
        )
    )
    valides = []
    exclus = []
    for ligne in lignes:
        id_source = ligne.pop("id_employee")
        try:
            profil = SalarieEntree.model_validate(ligne)
        except ValidationError:
            exclus.append(int(id_source))
            continue
        # nom_profil UNIQUE distingue les profils P4 des 10 profils synthétiques.
        nom_profil = f"P4-ID-{int(id_source)}"
        valides.append((nom_profil, profil.model_dump(mode="json")))

    return valides, exclus, len(central)


def importer(profils: list[tuple[str, dict]]) -> tuple[int, int]:
    """Insère les profils validés, sans toucher aux profils ni prédictions existants."""
    nouveaux = 0
    deja_presents = 0
    # Gestion automatique de la transaction : commit si succès, rollback sinon.
    with ouvrir_connexion() as connexion:
        if connexion.info.dbname != "attrition_rh":
            raise ValueError(
                f"Base inattendue : {connexion.info.dbname!r}. "
                "L'import doit utiliser la base attrition_rh."
            )
        with connexion.cursor() as curseur:
            for nom_profil, donnees in profils:
                curseur.execute(
                    """
                    INSERT INTO salaries_test (nom_profil, donnees)
                    VALUES (%s, %s)
                    ON CONFLICT (nom_profil) DO NOTHING
                    """,
                    (nom_profil, Jsonb(donnees)),
                )
                if curseur.rowcount == 1:
                    nouveaux += 1
                else:
                    deja_presents += 1
    return nouveaux, deja_presents


def main() -> None:
    parser = argparse.ArgumentParser(description="Import des salariés valides du P4")
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument(
        "--apply", action="store_true", help="Écrire dans PostgreSQL (sinon simulation)"
    )
    args = parser.parse_args()

    profils, exclus, total = charger_profils(args.data_dir)
    print(f"Salariés après jointure : {total}")
    print(f"Profils conformes : {len(profils)}")
    print(f"Profils exclus : {len(exclus)}")
    print(f"Identifiants exclus : {sorted(exclus)}")

    # Évite un import involontaire d'un dataset incomplet ou modifié.
    if total != NOMBRE_ATTENDU or len(profils) != VALIDES_ATTENDUS:
        raise SystemExit(
            "Import interrompu : les effectifs diffèrent de l'audit validé "
            f"({NOMBRE_ATTENDU} salariés, {VALIDES_ATTENDUS} conformes)."
        )

    if not args.apply:
        print("SIMULATION : aucune écriture PostgreSQL. Ajouter --apply pour importer.")
        return

    nouveaux, deja_presents = importer(profils)
    print(f"Import terminé : {nouveaux} nouveaux, {deja_presents} déjà présents.")
    print("Les profils synthétiques et l'historique des prédictions sont conservés.")


if __name__ == "__main__":
    main()
