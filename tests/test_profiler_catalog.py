import sqlite3

import pytest

from vda.sources import open_source


def test_profiles_and_infers_joins(catalog):
    shop = catalog.profiles["shop"]
    fks = {(f.column, f.ref_table) for f in shop.tables["orders"].fks}
    assert ("customer_id", "customers") in fks
    items = {(f.column, f.ref_table) for f in shop.tables["order_items"].fks}
    assert {("order_id", "orders"), ("product_id", "products")} <= items
    cols = {c.name: c for c in shop.tables["customers"].columns}
    assert cols["customer_id"].kind == "id"
    assert cols["customer_city"].kind == "text"
    assert any(v == "sao paulo" for v, _, _ in shop.values)


def test_picks_the_source_that_holds_the_answer(catalog):
    top = catalog.select("which product category brought in the most revenue")[0]
    assert top.source == "shop"
    names = [t.table for t in top.tables]
    assert "order_items" in names and "products" in names
    assert catalog.select("units sold per genre and artist")[0].source == "music"


def test_sqlite_is_read_only(shop_db):
    src = open_source("s", str(shop_db))
    with pytest.raises(Exception):
        src.internal("DELETE FROM customers")
    assert len(src.run("SELECT * FROM customers")) == 60


def test_row_limit(shop_db):
    assert len(open_source("s", str(shop_db)).run("SELECT * FROM orders", limit=7)) == 7
