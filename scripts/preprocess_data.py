from __future__ import annotations 

import argparse
import json
from pathlib import Path
from sentence_transformers import SentenceTransformer
from tqdm.rich import trange


from ai_alignment_linear_model_extension.preprocessing.soc_format_preprocessing import SOCFilePreprocessor
from ai_alignment_linear_model_extension.preprocessing.helpsteer_dataset_preprocessing import HelpSteerPreprocessor
# from rich.default_styles import args

def preprocess_soc_file(soc_data_path: str, soc_output_path: str, model_name: str = "sentence-transformers/all-mpnet-base-v2") -> dict:
    model = SentenceTransformer(model_name)
    data_path = Path(soc_data_path)
    output_path = Path(soc_output_path)
    # data_file_name = "00070-00000001.json"
    if Path(output_path).exists() is False:
        Path(output_path).mkdir(parents=True, exist_ok=True)

    soc_file_paths = list(data_path.glob("*.soc"))

    for i in trange(len(soc_file_paths), desc="Preprocessing .soc files"):
        soc_file_path = soc_file_paths[i]
        data_file_name = f"{soc_file_path.stem}.json"
        json_path = Path(f"{output_path}/{data_file_name}")
        if json_path.exists():
            print(f"Preprocessed data already exists for {soc_file_path}. Skipping.")
            continue

        preprocessor = SOCFilePreprocessor(soc_file_path, model=model)
        json_dict = preprocessor.generate_json_dict()

        print(f"Preprocessed data for {soc_file_path.name} to be saved to {json_path.name}")

        with open(json_path, "w") as f:
            json.dump(json_dict, f, indent=4)
        print(f"Preprocessed data saved to {json_path}")

def main():
    """
    Main function to preprocess a .soc file and generate a JSON dictionary.
    """
    type_data = "helpsteer"  # Change this to "soc" or "helpsteer" based on the dataset you want to preprocess
    if type_data == "soc":
        preprocess_soc_file(
            soc_data_path="data/raw/00070_habermas/",
            soc_output_path="data/processed/00070_habermas/",
            model_name="sentence-transformers/all-mpnet-base-v2"
        )
    elif type_data == "helpsteer":
        preprocessor = HelpSteerPreprocessor(
            dataset_name="nvidia/HelpSteer",
            output_path="data/processed/helpsteer_gte_modernbert_base/",
            embedding_model_name=(
                "Alibaba-NLP/gte-modernbert-base"
            ),
            device="cpu",  # Change to "cpu" if necessary.
            # None uses the model's default maximum sequence length.
            max_seq_length=8192,
        )
        summary = preprocessor.process()

        print("\nFinal summary:")
        print(json.dumps(summary, indent=4))
    else:
        raise ValueError(f"Unsupported data type: {type_data}. Only 'soc' and 'helpsteer' are supported.")
    "data/raw/00070_habermas/"
    "data/processed/00070_habermas/"
    # parser = argparse.ArgumentParser(description="Preprocess a .soc file to extract the number of alternatives and voters.")
    # parser.add_argument("soc_file_path", type=str, help="Path to the .soc file.")
    # parser.add_argument("--model", type=str, default="sentence-transformers/all-mpnet-base-v2", help="Sentence transformer model to use for encoding alternative descriptions.")
    # args = parser.parse_args()



if __name__ == "__main__":
    main()