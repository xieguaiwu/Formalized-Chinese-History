{
  "experiment": "e5_v2_distinguishability",
  "description": "Pairwise theory distinguishability with structurally different dynamics. 6 theories (Jin=4D, Turchin=3D, Olson/Khaldun/Acemoglu/Beer=2D) with qualitatively different ODE systems. For each pair, data is generated from the TRUE theory, and all 6 theories are fit via cross-dimensional OLS. Separability = (MSE_candidate - MSE_true) / (MSE_candidate + MSE_true).",
  "config": {
    "K": 3,
    "primary_T": 100,
    "primary_noise": 0.02,
    "seeds": 20,
    "T_sweep": [
      80,
      200,
      500
    ],
    "noise_sweep": [
      0.01,
      0.05,
      0.1
    ]
  },
  "results": {
    "separability_matrix": {
      "jin": {
        "jin": 0.0,
        "turchin": 0.8476,
        "olson": 0.827,
        "khaldun": 0.7204,
        "acemoglu": 0.9027,
        "beer": 0.9082
      },
      "turchin": {
        "turchin": 0.0,
        "jin": 0.779,
        "olson": 0.9389,
        "khaldun": 0.9456,
        "acemoglu": 0.9438,
        "beer": 0.976
      },
      "olson": {
        "olson": 0.0,
        "jin": 0.5473,
        "turchin": 0.8975,
        "khaldun": 0.8876,
        "acemoglu": 0.9151,
        "beer": 0.9611
      },
      "khaldun": {
        "khaldun": 0.0,
        "jin": 0.2471,
        "turchin": 0.9093,
        "olson": 0.8032,
        "acemoglu": 0.9091,
        "beer": 0.9489
      },
      "acemoglu": {
        "acemoglu": 0.0,
        "jin": 0.7423,
        "turchin": 0.9366,
        "olson": 0.9069,
        "khaldun": 0.9429,
        "beer": 0.9463
      },
      "beer": {
        "beer": 0.0,
        "jin": 0.4024,
        "turchin": 0.9588,
        "olson": 0.971,
        "khaldun": 0.9809,
        "acemoglu": 0.9725
      }
    },
    "pairwise_separability": {
      "jin_vs_jin": 0.0,
      "jin_vs_turchin": 0.8476,
      "jin_vs_olson": 0.827,
      "jin_vs_khaldun": 0.7204,
      "jin_vs_acemoglu": 0.9027,
      "jin_vs_beer": 0.9082,
      "turchin_vs_jin": 0.779,
      "turchin_vs_turchin": 0.0,
      "turchin_vs_olson": 0.9389,
      "turchin_vs_khaldun": 0.9456,
      "turchin_vs_acemoglu": 0.9438,
      "turchin_vs_beer": 0.976,
      "olson_vs_jin": 0.5473,
      "olson_vs_turchin": 0.8975,
      "olson_vs_olson": 0.0,
      "olson_vs_khaldun": 0.8876,
      "olson_vs_acemoglu": 0.9151,
      "olson_vs_beer": 0.9611,
      "khaldun_vs_jin": 0.2471,
      "khaldun_vs_turchin": 0.9093,
      "khaldun_vs_olson": 0.8032,
      "khaldun_vs_khaldun": 0.0,
      "khaldun_vs_acemoglu": 0.9091,
      "khaldun_vs_beer": 0.9489,
      "acemoglu_vs_jin": 0.7423,
      "acemoglu_vs_turchin": 0.9366,
      "acemoglu_vs_olson": 0.9069,
      "acemoglu_vs_khaldun": 0.9429,
      "acemoglu_vs_acemoglu": 0.0,
      "acemoglu_vs_beer": 0.9463,
      "beer_vs_jin": 0.4024,
      "beer_vs_turchin": 0.9588,
      "beer_vs_olson": 0.971,
      "beer_vs_khaldun": 0.9809,
      "beer_vs_acemoglu": 0.9725,
      "beer_vs_beer": 0.0
    },
    "identification_rate": {
      "jin": 1.0,
      "turchin": 1.0,
      "olson": 1.0,
      "khaldun": 1.0,
      "acemoglu": 1.0,
      "beer": 1.0
    },
    "overall_rate": 1.0,
    "by_T": {
      "80": 0.9917,
      "200": 1.0,
      "500": 1.0
    },
    "by_noise": {
      "0.01": 1.0,
      "0.05": 0.9917,
      "0.10": 0.9
    }
  },
  "primary_details": {
    "correct_counts": {
      "jin": 20,
      "turchin": 20,
      "olson": 20,
      "khaldun": 20,
      "acemoglu": 20,
      "beer": 20
    },
    "total_trials": {
      "jin": 20,
      "turchin": 20,
      "olson": 20,
      "khaldun": 20,
      "acemoglu": 20,
      "beer": 20
    }
  },
  "total_time_s": 6.4
}