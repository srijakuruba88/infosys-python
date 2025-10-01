import pandas as pd

# Load all sheets from the Excel file
excel_file = 'C:\Users\kurub\OneDrive\Desktop\infosys-python\TEC DATABASE-2.xlsx'  # Change this to your file name
all_sheets = pd.read_excel(excel_file, sheet_name=None)

# Concatenate all DataFrames (all sheets)
df_all = pd.concat(all_sheets.values(), ignore_index=True)

# Sort by BTech percentage column (replace 'BTech_Percentage' with your actual column name)
df_sorted = df_all.sort_values(by='BTech_Percentage', ascending=False)

# Get top 10 rows
top_10 = df_sorted.head(10)

# Save or display the result
print(top_10)
top_10.to_excel('top10_btech.xlsx', index=False)