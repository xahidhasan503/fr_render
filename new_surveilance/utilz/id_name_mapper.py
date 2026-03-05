import pandas as pd
import os

def create_mapping_dict(excel_file, key_column, value_columns):
    """
    Reads an Excel file and creates a dictionary mapping values from one
    column to another.

    Args:
        excel_file (str): The path to the Excel file.
        key_column (str): The name of the column to use for the dictionary keys.
        value_column (str): The name of the column to use for the dictionary values.

    Returns:
        dict: A dictionary mapping the key_column to the value_column.
    """
    # Check if the file exists
    if not os.path.exists(excel_file):
        print(f"Error: The file '{excel_file}' was not found.")
        return None

    try:
        # Read the Excel file into a pandas DataFrame
        df = pd.read_excel(excel_file)
        
        # drop other columns
        for col in df.columns:
            if col not in [key_column] + value_columns:
                df = df.drop(columns=[col])
                
        # converting joining_date column to iso_string
        if 'JOIN DATE' in df.columns:
            df['JOIN DATE'] = pd.to_datetime(df['JOIN DATE'], errors='coerce').dt.date.astype(str)
            df['JOIN DATE'] = df['JOIN DATE'].replace('NaT', '')

        # df = df.set_index(key_column)  # use card_no as index
        # mapping_dict = df.to_dict(orient="index")
        # Check if the specified columns exist in the DataFrame
        # if key_column not in df.columns or value_columns not in df.columns:
        #     print(f"Error: One or both of the columns ('{key_column}', '{value_columns}') were not found in the Excel file.")
        #     print(f"Available columns are: {list(df.columns)}")
        #     return None

        # Create the dictionary using a dictionary comprehension
        # zip() combines the two Series (columns) into a list of tuples
        # and dict() converts that to a dictionary.
        # mapping_dict = dict(zip(df[key_column], df[value_column]))
        # mapping_dict = df[value_columns].set_index(key_column).to_dict('index')
        mapping_dict = (
            df.groupby(key_column)
            .apply(lambda x: x.drop(columns=[key_column]).to_dict('records'))
            .to_dict()
        )



        return mapping_dict

    except Exception as e:
        print(f"An error occurred: {e}")
        return None

# --- Main part of the script ---
if __name__ == "__main__":
    # --- IMPORTANT: Change these values to match your file and columns ---
    filename = '../data/Known_Faces/standard_group/Employee Data.xlsx'  # Replace with the name of your Excel file
    key_col = 'CARD_NO'          # Replace with the name of your key column
    value_cols = ['NAME', 'DESIGNATION', 'DEPARTMENT', 'JOIN DATE']           # Replace with the name of your value column

    # Generate a dummy Excel file for demonstration if the file doesn't exist
    if not os.path.exists(filename):
        print(f"Creating a sample Excel file '{filename}' for demonstration.")
        data = {
            key_col: [1234, 5678, 9012, 3456],
            value_col: ['Alice', 'Bob', 'Charlie', 'David'],
            'other_data': ['A', 'B', 'C', 'D']
        }
        sample_df = pd.DataFrame(data)
        sample_df.to_excel(filename, index=False)

    # Call the function and get the dictionary
    my_dictionary = create_mapping_dict(filename, key_col, value_cols)

    # Print the resulting dictionary if it was created successfully
    if my_dictionary:
        print("Generated Dictionary:")
        print(my_dictionary)

