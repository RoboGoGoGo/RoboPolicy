import numpy as np
import pytest

from robopolicy.proprio_history import PROPRIO_LAGS, ProprioHistory, trajectory_features


@pytest.mark.parametrize("lags", [(), PROPRIO_LAGS])
def test_streamed_state_history_matches_demo_features_without_cross_episode_leakage(lags):
    data = np.random.default_rng(7).random((27, 11), dtype=np.float32)
    streaming = ProprioHistory(11, lags)
    expected = trajectory_features(data, lags)
    np.testing.assert_array_equal([streaming.append(row) for row in data], expected)
    streaming.reset()
    np.testing.assert_array_equal(streaming.append(data[-1]), trajectory_features(data[-1:], lags)[0])
