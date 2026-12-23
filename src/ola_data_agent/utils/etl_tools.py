import requests
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PROJECT_ROOT = DATA_DIR.parent.parent.parent


class EtlTools:

    def __init__(self):
        pass

    def _resolve_output_path(self, output_folder: str | Path | None) -> Path:
        if not output_folder:
            return DATA_DIR

        path = Path(output_folder)
        if path.is_absolute():
            return path

        parts = path.parts
        if parts and parts[0] == "src":
            return PROJECT_ROOT / path
        if parts and parts[0] == "data":
            return DATA_DIR.joinpath(*parts[1:])
        return DATA_DIR / path

    def extract_load(self,url:str,format : str, output_folder:str | None = None):

        """
        Extracts and loads data from a given URL to the specified output folder.

        Args:
            url (str): URL to extract data from.
            output_folder (str): Folder to save the extracted data to.

        Returns:
            str: Path to the extracted data file.
        """
        output_path = self._resolve_output_path(output_folder)
        output_path.mkdir(parents=True, exist_ok=True)

        try:
            response = requests.get(url)
            response.raise_for_status()
            data = response.json()

            filename = output_path / f"extracted_data.{format}"
            # using pandas so we can manipulate data later 
            df = pd.json_normalize(data['results'])
            if format == "csv":
                df.to_csv(filename, index=False)
            elif format == "json":
                df.to_json(filename, orient="records", lines=True)
            elif format == "parquet":
                df.to_parquet(filename, index=False)
            else:
                return f"Unsupported format: {format}"

            return f"Data successfully extracted and saved to {filename}"

        except requests.exceptions.RequestException as e:
            return f"Failed to extract data: {e}"

    def transform_load_context(self, file_path: str | Path) -> str:
        """
        Reads the specified data file and returns its first 3 rows as text context.

        Args:
            file_path (str | Path): The path to the file containing the data.

        Returns:
            str: String representation of the top 3 rows, or an error message.
        """
        path = Path(file_path)
        if not path.exists():
            return f"File not found: {path}"

        file_extension = path.suffix.lower()
        if file_extension == ".csv":
            df = pd.read_csv(path)
        elif file_extension == ".json":
            df = pd.read_json(path, lines=True)
        elif file_extension == ".parquet":
            df = pd.read_parquet(path)
        else:
            return f"Unsupported file format: {file_extension}"

        top_3_rows = str(df.head(3))

        return top_3_rows


    def execute_code(self,code:str):
        """
        This tool executes the provided code and returns the output.

        Args:
            code (str): The code to be executed.
        Returns:
            str: The output of the executed code or an error message if execution fails.
        """

        try:
            exec(code)
            return "Code executed successfully."
        except Exception as e:
            return f"Failed to execute code: {e}"
            
if __name__ == "__main__":
    obj = EtlTools()
    path = Path(__file__).resolve().parent.parent / "data" / "extracted_data.csv"
    print(obj.transform_load_context(path))
        

       

        