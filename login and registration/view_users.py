import sqlite3

conn = sqlite3.connect("users.db")
cursor = conn.cursor()

cursor.execute("SELECT * FROM users")
rows = cursor.fetchall()

print("ID | Username | Email | Password")
print("-" * 40)
for row in rows:
    print(row)

conn.close()
