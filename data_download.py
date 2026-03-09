"""
This script downloads a subset of the Hugging Face dataset:
  FreedomIntelligence/medical-o1-reasoning-SFT

It then saves the dataset locally so it can be:
  - Loaded quickly without re-downloading
  - Used for fine-tuning (e.g., with Unsloth / TRL / SFTTrainer)
  - Converted to other formats (JSON / CSV) if needed

We intentionally download only a slice of the training set (first 50,000 rows)
to keep disk usage and preprocessing time reasonable.
"""

# Import the Hugging Face datasets loader.
# load_dataset can download datasets from the Hugging Face Hub
# and return them as efficient Arrow-backed Dataset objects.
from datasets import load_dataset

# Import os for filesystem operations (creating folders, joining paths, etc.)
import os


# -----------------------------------------------------------------------------
# 1) Download a subset of the dataset from Hugging Face Hub
# -----------------------------------------------------------------------------

# This line downloads the dataset:
#   "FreedomIntelligence/medical-o1-reasoning-SFT"
# with configuration "en" (English subset).
#
# The 'split' argument uses Hugging Face slicing syntax:
#   "train[0:50000]" means:
#     - Take the "train" split
#     - Only keep rows 0 to 49,999 (50,000 examples total)
#
# Why do this?
#   - The full dataset can be large
#   - For experimentation and fine-tuning, a subset is often enough
#   - Faster download, faster preprocessing, less disk usage
#
dataset = load_dataset(
    "FreedomIntelligence/medical-o1-reasoning-SFT",
    "en",
    split="train[0:50000]",
)

# At this point:
#   dataset is a Hugging Face `Dataset` object
#   Each row typically contains fields like:
#     - "Question"
#     - "Complex_CoT"   (the chain-of-thought / reasoning)
#     - "Response"      (the final answer)


# -----------------------------------------------------------------------------
# 2) Create a local folder to store the dataset
# -----------------------------------------------------------------------------

# This is the base folder where we will save the dataset.
# You can change this path to anywhere you like.
save_folder = "./medical-o1-reasoning-SFT"

# os.makedirs(..., exist_ok=True) means:
#   - Create the directory if it does not exist
#   - Do NOT throw an error if it already exists
#
os.makedirs(save_folder, exist_ok=True)


# -----------------------------------------------------------------------------
# 3) Save the dataset locally in Hugging Face "disk" format (recommended)
# -----------------------------------------------------------------------------

# This saves the dataset in Hugging Face's native format:
#   - Uses Apache Arrow under the hood
#   - Very fast to reload later with load_from_disk()
#   - Preserves schema, column types, and metadata
#   - Ideal for training pipelines and large datasets
#
# The dataset will be saved under:
#   ./medical-o1-reasoning-SFT/hf_format/
#
dataset.save_to_disk(os.path.join(save_folder, "hf_format"))


# -----------------------------------------------------------------------------
# 4) Optional: Save in other formats (commented out)
# -----------------------------------------------------------------------------

# If you want a human-readable or interoperable format, you can also export:

# Option 2: Save as JSON (one big JSON file or JSON lines)
# Pros:
#   - Easy to inspect
#   - Easy to load in many tools
# Cons:
#   - Large files
#   - Slow to load for big datasets
#
# dataset.to_json(os.path.join(save_folder, "dataset.json"))

# Option 3: Save as CSV
# Pros:
#   - Can open in Excel / spreadsheets
# Cons:
#   - Loses nested structure
#   - Not ideal for large text fields (like long chain-of-thought)
#
# dataset.to_csv(os.path.join(save_folder, "dataset.csv"))


# -----------------------------------------------------------------------------
# 5) Final status message
# -----------------------------------------------------------------------------

# Print a friendly confirmation message so you know where the data went.
print(f"Dataset saved to {save_folder}/")


