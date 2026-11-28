from vda.correction import DomainCorrector


def make():
    c = DomainCorrector()
    c.add_values("shop", [("sao paulo", "customers", "customer_city"), ("rio de janeiro", "customers", "customer_city"),
                          ("cama_mesa_banho", "products", "product_category_name"),
                          ("beleza_saude", "products", "product_category_name"), ("Iron Maiden", "artists", "name")])
    return c


def test_fixes_misheard_city():
    r = make().correct("total revenue from sow paolo last year")
    assert "sao paulo" in r.corrected
    assert r.changed and r.changed[0].locations[0].column == "customer_city"


def test_fixes_category_spoken_with_spaces():
    r = make().correct("how many orders for cama mesa banyo")
    assert "cama_mesa_banho" in r.corrected


def test_fixes_names():
    assert "Iron Maiden" in make().correct("albums by iron maidan").corrected


def test_leaves_ordinary_words_alone():
    q = "show me the top customers by revenue per month"
    assert make().correct(q).corrected == q


def test_exact_match_is_tagged_not_changed():
    r = make().correct("orders in rio de janeiro")
    assert r.corrected == "orders in rio de janeiro" and r.matches and not r.changed
