import pytest

from vda.guard import UnsafeQuery, check_sql

TABLES = {"orders": ["order_id", "price"], "users": ["id", "password"], "customer": ["id", "email", "country"]}

SAFE = [
    "SELECT * FROM orders",
    "SELECT COUNT(*) FROM orders o JOIN users u ON o.order_id = u.id",
    "WITH x AS (SELECT * FROM orders) SELECT * FROM x",
    "SELECT order_id FROM orders UNION SELECT CAST(id AS TEXT) FROM users",
    "SELECT country, COUNT(email) AS n FROM customer GROUP BY country",
    "SELECT COUNT(*) FROM customer WHERE email LIKE '%gmail%'",
]
UNSAFE = [
    "DROP TABLE orders",
    "DELETE FROM orders",
    "UPDATE orders SET price = 0",
    "INSERT INTO orders VALUES (1, 2)",
    "SELECT 1; DELETE FROM orders",
    "SELECT password FROM users",
    "SELECT * FROM users",
    "SELECT pg_sleep(10)",
    "SELECT * FROM pg_shadow",
    "SELECT * FROM sqlite_master",
    "SELECT * INTO copy FROM orders",
    "SELECT * FROM read_csv('/etc/passwd')",
    "PRAGMA table_info(orders)",
    "SELECT * FROM orders FOR UPDATE",
    "ATTACH DATABASE 'x.db' AS x",
    "GRANT ALL ON orders TO public",
    "SELECT email, country FROM customer",
    "SELECT version()",
]


@pytest.mark.parametrize("sql", SAFE)
def test_safe(sql):
    check_sql(sql, "postgres", TABLES)


@pytest.mark.parametrize("sql", UNSAFE)
def test_unsafe(sql):
    with pytest.raises(UnsafeQuery) as e:
        check_sql(sql, "postgres", TABLES)
    assert not e.value.repairable


def test_unknown_table_is_repairable():
    with pytest.raises(UnsafeQuery) as e:
        check_sql("SELECT * FROM ordres", "postgres", TABLES)
    assert e.value.repairable
