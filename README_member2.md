# Project layout / how to run

    pip install -r requirements.txt
    python run_all.py            # runs every available step and prints a summary

Member 2 files (project root): data_loader.py, test_data_loader.py,
visualize_augmentations.py, compute_stats.py, run_all.py

Other members import with:  from data_loader import get_loaders, get_eval_transform, denormalize
Member 1 scripts are in prepare_data/ (their ROOT now points to the project root).
