# Put the competition data here

This folder is empty in git — the CSVs are ~475 MB and are not redistributed.

Download both files from the competition's **Data** tab on Kaggle and drop them
in this folder:

    data/fraudTrain.csv     1,402,996 rows   ~360 MB   (labelled, has is_fraud)
    data/fraudTest.csv        469,843 rows   ~115 MB   (no labels)

Then from the repository root:

    python check_setup.py

which verifies the files are the right ones before you spend 45 minutes on a run.

Note: `fraudTest.csv` has been through Excel — `cc_num` is mangled into
scientific notation and timestamps have lost their seconds. That is expected and
is handled in `work/prep.py`; do not try to "fix" the file.
