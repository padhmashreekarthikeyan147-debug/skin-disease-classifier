import sqlite3

def create_table():
    conn = sqlite3.connect("history.db")
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS history(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        disease TEXT,
        confidence REAL
    )
    """)

    conn.commit()
    conn.close()

def insert_record(disease, confidence):
    conn = sqlite3.connect("history.db")
    cur = conn.cursor()

    cur.execute(
        "INSERT INTO history(disease, confidence) VALUES (?,?)",
        (disease, confidence)
    )

    conn.commit()
    conn.close()

def get_history():
    conn = sqlite3.connect("history.db")
    cur = conn.cursor()

    cur.execute("SELECT * FROM history")

    data = cur.fetchall()

    conn.close()

    return data