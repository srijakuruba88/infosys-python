import sqlite3

db_file = "users.db"

conn = sqlite3.connect(db_file)
cursor = conn.cursor()

# Check if 'role' column exists
cursor.execute("PRAGMA table_info(users)")
columns = [col[1] for col in cursor.fetchall()]

if "role" not in columns:
    print("[INFO] Adding 'role' column...")
    cursor.execute("ALTER TABLE users ADD COLUMN role TEXT DEFAULT 'user'")
    conn.commit()

    # Ensure admin user exists
    cursor.execute("SELECT * FROM users WHERE username='admin'")
    admin = cursor.fetchone()
    if not admin:
        from werkzeug.security import generate_password_hash
        cursor.execute("INSERT INTO users (username, email, password, role) VALUES (?, ?, ?, ?)",
                       ("admin", "admin@example.com", generate_password_hash("admin123"), "admin"))
        conn.commit()
        print("[INFO] Default admin created (username: admin, password: admin123)")
    else:
        print("[INFO] Admin already exists.")

else:
    print("[INFO] 'role' column already exists.")

conn.close()
print("[INFO] Migration complete ✅")
