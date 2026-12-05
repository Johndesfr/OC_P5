"""Audit sans modification des trois CSV RH du P4 avant import PostgreSQL.

À placer dans API_Attrition_Fastapi/scripts/auditer_dataset_p4.py.
Exécution depuis API_Attrition_Fastapi :
    poetry run python -m scripts.auditer_dataset_p4 --data-dir "CHEMIN_DOSSIER_CSV"
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from app.schemas import SalarieEntree


NOMS_FICHIERS = (
    "extrait_sirh.csv",
    "extrait_eval.csv",
    "extrait_sondage.csv",
)
COLONNES_HORS_MODELE = {
    "id_employee",
    "eval_number",
    "a_quitte_l_entreprise",
}


def auditer(data_dir: Path) -> int:
    fichiers = [data_dir / nom for nom in NOMS_FICHIERS]
    absents = [str(chemin) for chemin in fichiers if not chemin.is_file()]
    if absents:
        print("Fichiers CSV introuvables :")
        for chemin in absents:
            print(" -", chemin)
        return 2

    sirh, evaluation, sondage = [pd.read_csv(chemin) for chemin in fichiers]

    if "id_employee" not in sirh or "eval_number" not in evaluation or "code_sondage" not in sondage:
        print("Clés de jointure manquantes : id_employee, eval_number ou code_sondage.")
        return 2

    # Jointures identiques à celles du notebook P4.
    evaluation = evaluation.copy()
    ids_eval = evaluation["eval_number"].astype(str).str.extract(r"(\d+)", expand=False)
    if ids_eval.isna().any():
        print("Certains identifiants eval_number sont illisibles.")
        return 2
    evaluation["id_employee"] = ids_eval.astype(int)
    sondage = sondage.rename(columns={"code_sondage": "id_employee"})

    try:
        central = (
            sirh.merge(evaluation, on="id_employee", how="inner", validate="one_to_one")
                .merge(sondage, on="id_employee", how="inner", validate="one_to_one")
        )
    except (ValueError, KeyError) as erreur:
        print("Échec des jointures :", erreur)
        return 2

    champs_api = list(SalarieEntree.model_fields)
    champs_manquants = sorted(set(champs_api) - set(central.columns))
    champs_supplementaires = sorted(set(central.columns) - set(champs_api) - COLONNES_HORS_MODELE)

    print("\n=== Audit de correspondance P4 → P5 ===")
    print("Lignes SIRH / évaluations / sondage :", len(sirh), len(evaluation), len(sondage))
    print("Salariés après jointure :", len(central))
    print("Champs requis par SalarieEntree :", len(champs_api))
    print("Champs manquants dans le P4 :", champs_manquants)
    print("Autres colonnes non requises par le schéma :", champs_supplementaires)
    print("Identifiants source uniques :", central["id_employee"].is_unique)

    if champs_manquants:
        print("\nAudit arrêté : les colonnes attendues par l'API sont incomplètes.")
        return 2

    # Passage par JSON pour obtenir les types Python natifs exigés par
    # le mode strict de Pydantic (au lieu de np.int64 / np.float64).
    enregistrements = json.loads(
        central[["id_employee", *champs_api]].to_json(
            orient="records", force_ascii=False
        )
    )

    erreurs_par_champ = Counter()
    exemples_ids = []
    nb_valides = 0

    for ligne in enregistrements:
        id_source = ligne.pop("id_employee")
        try:
            SalarieEntree.model_validate(ligne)
            nb_valides += 1
        except ValidationError as erreur:
            if len(exemples_ids) < 10:
                exemples_ids.append(id_source)
            for detail in erreur.errors():
                chemin = ".".join(map(str, detail["loc"])) or "règle métier globale"
                erreurs_par_champ[chemin] += 1

    print("\n=== Validation Pydantic ===")
    print("Salariés valides :", nb_valides)
    print("Salariés non conformes :", len(enregistrements) - nb_valides)
    if erreurs_par_champ:
        print("Erreurs par champ / règle :")
        for champ, nombre in erreurs_par_champ.most_common():
            print(f" - {champ} : {nombre}")
        print("Exemples d'ID source à examiner (maximum 10) :", exemples_ids)
        print("Aucune donnée RH brute n'a été affichée ou modifiée.")
        return 1

    print("Tous les salariés respectent le contrat Pydantic.")
    print("Aucune donnée n'a été importée ni modifiée.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit des trois CSV du projet P4")
    parser.add_argument(
        "--data-dir",
        required=True,
        type=Path,
        help="Dossier contenant extrait_sirh.csv, extrait_eval.csv et extrait_sondage.csv",
    )
    args = parser.parse_args()
    raise SystemExit(auditer(args.data_dir))


if __name__ == "__main__":
    main()
