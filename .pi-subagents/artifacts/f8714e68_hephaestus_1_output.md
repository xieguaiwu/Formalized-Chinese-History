{
  "experiment": "seshat_real_data_prediction",
  "data_source": "Equinox_on_GitHub_June9_2022.xlsx",
  "config": {
    "time_step": 25,
    "horizon": 10,
    "n_civilizations_total": 12,
    "n_civilizations_with_data": 12,
    "skipped_civilizations": [],
    "variables_used": [
      "Hier",
      "Gov",
      "Infra",
      "Info",
      "Money",
      "ReligLev",
      "Pop",
      "Terr",
      "Cap",
      "PolPop",
      "PolTerr",
      "CapPop",
      "AdmLev",
      "MilLev"
    ]
  },
  "results": {
    "real_data": {
      "loco_c_index_mean": 0.4382,
      "loco_c_index_std": 0.1204,
      "loco_brier_mean": 0.2863,
      "loco_brier_std": 0.0354,
      "random_baseline_c_mean": 0.5089,
      "n_valid_folds": 12,
      "n_total_folds": 12,
      "per_civilization": {
        "Andean": {
          "status": "evaluated",
          "c_index": 0.5671,
          "brier": 0.2507,
          "n_test": 95,
          "n_train": 1149,
          "n_train_civs": 11,
          "positive_rate": 0.4316
        },
        "CentralAsia": {
          "status": "evaluated",
          "c_index": 0.5976,
          "brier": 0.2831,
          "n_test": 71,
          "n_train": 1173,
          "n_train_civs": 11,
          "positive_rate": 0.5775
        },
        "China_YellowRiver": {
          "status": "evaluated",
          "c_index": 0.4044,
          "brier": 0.2936,
          "n_test": 147,
          "n_train": 1097,
          "n_train_civs": 11,
          "positive_rate": 0.4422
        },
        "Egypt": {
          "status": "evaluated",
          "c_index": 0.2746,
          "brier": 0.2814,
          "n_test": 139,
          "n_train": 1105,
          "n_train_civs": 11,
          "positive_rate": 0.4388
        },
        "Europe": {
          "status": "evaluated",
          "c_index": 0.4069,
          "brier": 0.2991,
          "n_test": 97,
          "n_train": 1147,
          "n_train_civs": 11,
          "positive_rate": 0.3299
        },
        "India_Deccan": {
          "status": "evaluated",
          "c_index": 0.4894,
          "brier": 0.3435,
          "n_test": 83,
          "n_train": 1161,
          "n_train_civs": 11,
          "positive_rate": 0.6988
        },
        "Japan": {
          "status": "evaluated",
          "c_index": 0.4963,
          "brier": 0.2719,
          "n_test": 85,
          "n_train": 1159,
          "n_train_civs": 11,
          "positive_rate": 0.5412
        },
        "Mesoamerica": {
          "status": "evaluated",
          "c_index": 0.584,
          "brier": 0.2018,
          "n_test": 131,
          "n_train": 1113,
          "n_train_civs": 11,
          "positive_rate": 0.2137
        },
        "Mesopotamia": {
          "status": "evaluated",
          "c_index": 0.3467,
          "brier": 0.3064,
          "n_test": 187,
          "n_train": 1057,
          "n_train_civs": 11,
          "positive_rate": 0.3155
        },
        "Persia": {
          "status": "evaluated",
          "c_index": 0.5415,
          "brier": 0.2804,
          "n_test": 79,
          "n_train": 1165,
          "n_train_civs": 11,
          "positive_rate": 0.4937
        },
        "Rome": {
          "status": "evaluated",
          "c_index": 0.2331,
          "brier": 0.3364,
          "n_test": 79,
          "n_train": 1165,
          "n_train_civs": 11,
          "positive_rate": 0.4937
        },
        "SoutheastAsia": {
          "status": "evaluated",
          "c_index": 0.3169,
          "brier": 0.2868,
          "n_test": 51,
          "n_train": 1193,
          "n_train_civs": 11,
          "positive_rate": 0.4118
        }
      }
    },
    "synthetic_baseline": {
      "available": true,
      "synthetic_loco_c_index": {
        "combined": 0.5571,
        "jin": 0.4901,
        "turchin": 0.4622,
        "olson": 0.4446,
        "khaldun": 0.4285,
        "acemoglu": 0.4409,
        "beer": 0.4799,
        "random": 0.4779
      },
      "synthetic_loco_brier": {
        "combined": 0.2574,
        "jin": 0.2617,
        "turchin": 0.2614,
        "olson": 0.2539,
        "khaldun": 0.2611,
        "acemoglu": 0.2505,
        "beer": 0.2538,
        "random": 0.3402
      }
    }
  },
  "runtime_seconds": 21.75
}