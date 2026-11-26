"""UrduSpeech Intelligence."""
import warnings

import pandas as pd

# pandas 3 stores strings as Arrow arrays by default; scikit-learn's CV
# indexing cannot slice those. Keep classic object-dtype strings (pinned pandas<4).
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    try:
        pd.set_option("future.infer_string", False)
    except (KeyError, pd.errors.OptionError):
        pass
