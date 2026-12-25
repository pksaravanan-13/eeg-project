import mne
import numpy as np
import pytest
import yaml

from group_decode_study import _format_report, count_over_threshold, paired_test, main


def test_count_over_threshold_counts_trials_with_any_channel_above_the_limit():
    data = np.zeros((4, 2, 10))
    data[0, 1, 3] = 151e-6                         # one channel above: counted
    data[1, 0, 3], data[1, 0, 7] = 80e-6, -80e-6   # 160 uV peak to peak: counted
    data[2, :, 5] = 149e-6                         # below on both channels: kept
    epochs = mne.EpochsArray(data, mne.create_info(2, 100.0, "eeg"), verbose=False)
    assert count_over_threshold(epochs, 150.0) == 2
    assert len(epochs) == 4  # the input is not changed


def test_report_states_the_measured_count_not_a_fixed_claim():
    result = {"n_subjects": 2, "subjects": [1, 2], "mean_no_cleaning": 0.5, "mean_ica_cleaned": 0.5,
              "wilcoxon_stat": 1.0, "p_value": 0.9, "n_over_threshold": 7, "n_trials": 9, "threshold_uv": 150.0}
    text = _format_report(result)
    assert "7 of 9 trials (78%)" in text
    assert "100%" not in text and "every trial" not in text


def test_paired_test_reports_higher_ica_mean_correctly():
    acc_no_rejection = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
    acc_ica_cleaned = np.array([0.7, 0.7, 0.7, 0.7, 0.7])

    result = paired_test(acc_no_rejection, acc_ica_cleaned)

    assert result["n_subjects"] == 5
    assert result["mean_no_cleaning"] == pytest.approx(0.5)
    assert result["mean_ica_cleaned"] == pytest.approx(0.7)
    assert 0.0 <= result["p_value"] <= 1.0


def test_paired_test_near_identical_arms_gives_high_p_value():
    # Wilcoxon requires at least one non-zero paired difference, so use
    # near-identical (not exactly identical) arms for this edge case.
    acc_no_rejection = np.array([0.60, 0.55, 0.62, 0.58])
    acc_ica_cleaned = np.array([0.60, 0.55, 0.62, 0.581])

    result = paired_test(acc_no_rejection, acc_ica_cleaned)

    assert result["p_value"] > 0.5


@pytest.mark.slow
def test_main_runs_end_to_end_on_two_subjects(tmp_path):
    # Requires network access to fetch PhysioNet EEGBCI runs on first use.
    # The report goes to tmp_path, so this run cannot replace the committed 15-subject report.
    with open("config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["paths"]["reports"] = str(tmp_path)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    result = main(subjects=[1, 2], cfg_path=str(cfg_path))

    assert result["n_subjects"] == 2
    assert 0.0 <= result["mean_no_cleaning"] <= 1.0
    assert 0.0 <= result["mean_ica_cleaned"] <= 1.0
    assert 0.0 <= result["p_value"] <= 1.0
