import sys
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
from db import get_connection, init_db, clean_name


PEANUT_TERMS = [
    "peanut", "groundnut", "ground nut", "arachis", "arachis oil",
    "arachis hypogaea", "groundnut oil", "peanut oil", "peanut butter",
    "peanut flour", "monkey nut", "earth nut", "goober",
]

LENTIL_TERMS = [
    "lentil", "red lentil", "green lentil", "puy lentil", "lentil flour",
    "masoor", "dal", "dhal", "dahl",
]

PULSE_TERMS = [
    "pulse", "chickpea", "garbanzo", "split pea", "dried pea", "black-eyed pea",
    "pigeon pea", "kidney bean", "black bean", "haricot bean", "butter bean",
    "borlotti bean", "cannellini bean", "mung bean", "adzuki bean",
    "broad bean", "fava bean", "gram flour", "besan", "hummus",
]

SOYA_TERMS = [
    "soya", "soy", "soybean", "soya bean", "soja", "soy sauce", "tofu",
    "tempeh", "miso", "edamame", "tamari", "soya lecithin", "soy lecithin",
    "soya flour",
]

LUPIN_TERMS = ["lupin", "lupine", "lupin flour", "lupin seed"]

OTHER_LEGUME_TERMS = ["pea", "peas", "green bean", "runner bean"]


SYNONYMS = {
    "peanuts": PEANUT_TERMS,

    "tree nuts": [
        "nut", "mixed nuts", "almond", "hazelnut", "walnut", "cashew", "pecan",
        "brazil nut", "pistachio", "macadamia", "queensland nut", "cobnut",
        "filbert", "marzipan", "praline", "frangipane", "gianduja", "nougat",
        "orgeat",
    ],

    "sesame": [
        "sesame", "sesame seed", "sesame oil", "sesame flour", "tahini",
        "tahina", "til", "gingelly", "gingelly oil", "benne", "benne seed",
        "sim sim", "halva", "halwa", "gomashio", "sesamum indicum",
        "hummus",
    ],

    "legumes": (
        PEANUT_TERMS + LENTIL_TERMS + PULSE_TERMS + SOYA_TERMS
        + LUPIN_TERMS + OTHER_LEGUME_TERMS
    ),

    "pulses": LENTIL_TERMS + PULSE_TERMS,

    "lentils": LENTIL_TERMS,

    "apple": [
        "apple", "apple juice", "apple puree", "apple sauce", "applesauce",
        "apple concentrate", "apple juice concentrate", "apple extract",
        "apple flavouring", "dried apple", "apple cider vinegar",
        "cider", "cider vinegar", "calvados", "malus domestica",
    ],


    "soya": SOYA_TERMS,
    "lupin": LUPIN_TERMS,

    "milk": [
        "milk", "skimmed milk", "skimmed milk powder", "milk powder",
        "whole milk", "milk solids", "whey", "whey powder", "casein",
        "caseinate", "sodium caseinate", "lactose", "lactalbumin", "butter",
        "buttermilk", "cream", "ghee", "yoghurt", "yogurt", "cheese",
    ],

    "eggs": [
        "egg", "egg white", "egg yolk", "dried egg", "albumen", "ovalbumin",
        "ovomucoid", "lysozyme", "mayonnaise", "meringue",
    ],

    "gluten": [
        "wheat", "wheat flour", "barley", "barley malt", "malt", "malt extract",
        "rye", "oats", "spelt", "kamut", "semolina", "durum", "couscous",
        "bulgur", "seitan",
    ],

    "mustard": [
        "mustard", "mustard seed", "mustard flour", "mustard oil",
        "dijon mustard", "wholegrain mustard",
    ],

    "fish": [
        "fish", "anchovy", "cod", "haddock", "salmon", "tuna", "mackerel",
        "sardine", "trout", "fish sauce", "worcestershire sauce", "isinglass",
    ],

    "crustaceans": [
        "crustacean", "prawn", "shrimp", "crab", "lobster", "crayfish",
        "langoustine", "scampi", "krill",
    ],

    "molluscs": [
        "mollusc", "mussel", "oyster", "squid", "calamari", "scallop", "clam",
        "whelk", "snail", "octopus", "cuttlefish", "oyster sauce",
    ],

    "celery": ["celery", "celeriac", "celery salt", "celery seed"],

    "sulphites": [
        "sulphite", "sulfite", "sulphur dioxide", "sulfur dioxide",
        "sodium sulphite", "sodium metabisulphite", "potassium metabisulphite",
        "e220", "e221", "e222", "e223", "e224", "e226", "e227", "e228",
    ],
}


def main() -> None:
    init_db()

    rows = []
    for canonical, terms in SYNONYMS.items():
        for term in terms:
            t, c = clean_name(term), clean_name(canonical)
            if t and c:
                rows.append((t, c))

    with closing(get_connection()) as conn, conn:
        conn.executemany(
            "INSERT OR IGNORE INTO synonyms (term, canonical) VALUES (?, ?)", rows
        )

    with closing(get_connection()) as conn:
        total = conn.execute("SELECT COUNT(*) FROM synonyms").fetchone()[0]
        distinct = conn.execute(
            "SELECT COUNT(DISTINCT term) FROM synonyms"
        ).fetchone()[0]
        print(f"Synonym rows: {total} | distinct terms: {distinct}")
        for r in conn.execute(
            "SELECT canonical, COUNT(*) AS n FROM synonyms "
            "GROUP BY canonical ORDER BY n DESC"
        ):
            print(f"  {r['canonical']}: {r['n']}")


if __name__ == "__main__":
    main()