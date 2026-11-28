import random
import sqlite3
from pathlib import Path

import logging

import pytest

logging.getLogger("vda").disabled = True  # keep test runs out of logs/vda.log

from vda.catalog import Catalog
from vda.sources import open_source


class FakeLLM:
    """Returns scripted JSON plans and records every prompt it saw."""

    def __init__(self, plans=None, spoken="Sales peaked in March. That is about 20% above average."):
        self.plans = list(plans or [])
        self.prompts = []
        self.spoken = spoken

    def json(self, prompt, system=""):
        self.prompts.append(prompt)
        return self.plans.pop(0)

    def stream(self, prompt, system=""):
        for i in range(0, len(self.spoken), 7):
            yield self.spoken[i:i + 7]

    def embed(self, texts):
        return None


@pytest.fixture
def shop_db(tmp_path) -> Path:
    """A small shop database with NO declared foreign keys (they must be inferred)."""
    random.seed(1)
    path = tmp_path / "shop.sqlite"
    con = sqlite3.connect(path)
    con.executescript("""
        CREATE TABLE customers (customer_id TEXT, customer_city TEXT, customer_state TEXT);
        CREATE TABLE products (product_id TEXT, product_category_name TEXT);
        CREATE TABLE orders (order_id TEXT, customer_id TEXT, order_purchase_timestamp TEXT, order_status TEXT);
        CREATE TABLE order_items (order_id TEXT, product_id TEXT, price REAL);
        CREATE TABLE app_users (id INTEGER, login TEXT, password_hash TEXT);
    """)
    cities = [("sao paulo", "SP"), ("rio de janeiro", "RJ"), ("belo horizonte", "MG"), ("curitiba", "PR")]
    cats = ["cama_mesa_banho", "beleza_saude", "esporte_lazer", "informatica_acessorios", "relogios_presentes"]
    hexid = lambda: "%032x" % random.getrandbits(128)
    custs = [(hexid(), *random.choice(cities)) for _ in range(60)]
    prods = [(hexid(), random.choice(cats)) for _ in range(40)]
    con.executemany("INSERT INTO customers VALUES (?,?,?)", custs)
    con.executemany("INSERT INTO products VALUES (?,?)", prods)
    for i in range(300):
        oid = hexid()
        con.execute("INSERT INTO orders VALUES (?,?,?,?)",
                    (oid, random.choice(custs)[0], f"2018-{random.randint(1, 8):02d}-{random.randint(1, 28):02d} 10:00:00",
                     random.choice(["delivered", "shipped", "canceled"])))
        for _ in range(random.randint(1, 3)):
            con.execute("INSERT INTO order_items VALUES (?,?,?)", (oid, random.choice(prods)[0], round(random.uniform(5, 500), 2)))
    con.execute("INSERT INTO app_users VALUES (1, 'admin', 'x9f')")
    con.commit()
    con.close()
    return path


@pytest.fixture
def music_csv(tmp_path) -> Path:
    p = tmp_path / "albums.csv"
    p.write_text("album_id,artist,title,genre,units_sold\n" + "\n".join(
        f"{i},{a},Album {i},{g},{100 * i}" for i, (a, g) in enumerate(
            [("Iron Maiden", "Metal"), ("AC/DC", "Rock"), ("Miles Davis", "Jazz"), ("Adele", "Pop")] * 3, 1)))
    return p


@pytest.fixture
def catalog(shop_db, music_csv) -> Catalog:
    cat = Catalog()
    cat.add_source(open_source("shop", str(shop_db)))
    cat.add_source(open_source("music", str(music_csv)))
    return cat
