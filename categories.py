"""Fixed mapping from Open Food Facts category tags to the 13 categories in scope
of the UK less-healthy-food rules (Food (Promotion and Placement) (England)
Regulations 2021, Schedule 1; same list used by the advertising regulations).
A product is in scope if any of its tags matches; the first matching category
(in this order) is its category for reweighting."""
IN_SCOPE = {
    "soft_drinks": ["en:sodas", "en:soft-drinks", "en:carbonated-drinks", "en:sweetened-beverages",
                    "en:flavoured-soft-drinks", "en:colas", "en:energy-drinks", "en:iced-teas",
                    "en:dairy-drinks", "en:flavoured-milks"],
    "savoury_snacks": ["en:salty-snacks", "en:crisps", "en:potato-crisps", "en:corn-chips", "en:popcorn",
                       "en:pretzels", "en:tortilla-chips"],
    "breakfast_cereals": ["en:breakfast-cereals", "en:mueslis", "en:granolas", "en:extruded-cereals"],
    "confectionery": ["en:confectioneries", "en:chocolates", "en:candies", "en:chocolate-candies",
                      "en:candy-chocolate-bars", "en:bonbons", "en:gummi-candies"],
    "ice_cream": ["en:ice-creams-and-sorbets", "en:ice-creams", "en:frozen-desserts", "en:ice-lollies"],
    "cakes": ["en:cakes", "en:cupcakes", "en:cheesecakes", "en:muffins", "en:sweet-pies"],
    "biscuits_bars": ["en:biscuits", "en:sweet-biscuits", "en:cereal-bars", "en:bars", "en:shortbread-cookies",
                      "en:chocolate-biscuits", "en:cookies"],
    "morning_goods": ["en:viennoiseries", "en:brioches", "en:pastries", "en:croissants", "en:crepes-and-pancakes",
                      "en:waffles", "en:doughnuts", "en:scones", "en:pains-au-chocolat"],
    "yoghurts": ["en:yogurts", "en:fruit-yogurts", "en:fromage-frais"],
    "desserts": ["en:desserts", "en:puddings", "en:dairy-desserts", "en:dessert-mixes"],
    "pizza": ["en:pizzas", "en:frozen-pizzas"],
    "potato_products": ["en:fries", "en:chips-and-fries", "en:potato-preparations", "en:hash-browns",
                        "en:potato-croquettes"],
    "ready_meals": ["en:meals", "en:microwave-meals", "en:frozen-ready-made-meals", "en:breaded-products",
                    "en:sandwiches", "en:refrigerated-meals", "en:pasta-dishes", "en:rice-dishes"],
}
DRINK_TAGS = ["en:beverages", "en:beverages-and-beverages-preparations"]
ALCOHOL_TAGS = ["en:alcoholic-beverages", "en:wines", "en:beers", "en:spirits"]
PLAIN_EXCLUDE = ["en:plain-yogurts", "en:natural-yogurts", "en:plain-fermented-dairy-desserts"]
FRUIT_HEAVY = ["en:fruit-yogurts", "en:fruit-based-foods", "en:fruits-based-foods", "en:fruit-based-beverages",
               "en:fermented-dairy-desserts-with-fruits", "en:juices-and-nectars", "en:smoothies",
               "en:dried-fruits", "en:fruit-preserves", "en:cereals-with-fruits", "en:mueslis-with-fruits"]
OWN_LABEL = ["tesco", "sainsbury-s", "asda", "morrisons", "waitrose", "m-s", "marks-spencer", "co-op",
             "aldi", "lidl", "iceland", "ocado", "carrefour", "auchan", "leclerc", "intermarche", "monoprix",
             "casino", "u", "dia", "hacendado", "mercadona", "coop", "esselunga", "conad", "edeka", "rewe",
             "ja", "gut-bio", "k-classic", "albert-heijn", "jumbo", "delhaize", "colruyt", "boni", "dunnes-stores",
             "supervalu"]
