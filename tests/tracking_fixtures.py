"""Test stand-in for the tracking callback registered by Ultralytics."""
from unittest.mock import Mock


def tracking_model(**kwargs):
    def on_predict_postprocess_end(_predictor):
        pass

    on_predict_postprocess_end.__module__ = "ultralytics.trackers.track"
    return Mock(callbacks={"on_predict_postprocess_end": [on_predict_postprocess_end]}, **kwargs)
