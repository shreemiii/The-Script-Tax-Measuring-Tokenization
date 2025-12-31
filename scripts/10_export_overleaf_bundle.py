import os
import argparse
import shutil
import zipfile
import glob

def get_latest_run(output_root="outputs"):
    runs = glob.glob(os.path.join(output_root, "20*"))
    if not runs:
        return None
    return sorted(runs)[-1]

def main(run_dir=None):
    if run_dir is None:
        run_dir = get_latest_run()
        if not run_dir:
            print("No run directory found.")
            return

    run_id = os.path.basename(run_dir)
    bundle_name = f"overleaf_bundle_{run_id}"
    bundle_dir = os.path.join("overleaf_bundle", run_id)
    os.makedirs(bundle_dir, exist_ok=True)
    
    print(f"Bundling assets from {run_dir} and latex_paper/ into {bundle_dir}...")

    # 1. Copy LaTeX Templates
    shutil.copytree("latex_paper", bundle_dir, dirs_exist_ok=True)
    
    # 2. Copy Figures and Tables from Assets
    asset_dir = os.path.join("paper_assets", run_id)
    if os.path.exists(asset_dir):
        # Copy figures
        for fig in glob.glob(os.path.join(asset_dir, "*.png")) + glob.glob(os.path.join(asset_dir, "*.pdf")):
            shutil.copy(fig, bundle_dir)
        # Copy tex tables
        for tex in glob.glob(os.path.join(asset_dir, "*.tex")):
            shutil.copy(tex, bundle_dir)
        # Copy numbers JSON
        num_json = os.path.join(asset_dir, "numbers_to_quote.json")
        if os.path.exists(num_json):
            shutil.copy(num_json, bundle_dir)
    else:
        print(f"Warning: Asset directory {asset_dir} not found. Run scripts/08_export_paper_assets.py first.")

    # 3. Create ZIP
    zip_path = f"overleaf_bundle/{run_id}.zip"
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(bundle_dir):
            for file in files:
                abs_path = os.path.join(root, file)
                rel_path = os.path.relpath(abs_path, bundle_dir)
                zipf.write(abs_path, rel_path)

    print(f"Done. Overleaf bundle ZIP: {zip_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=str, default=None)
    args = parser.parse_args()
    main(args.run_dir)
