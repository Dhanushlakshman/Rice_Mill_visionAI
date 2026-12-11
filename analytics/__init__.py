"""Video analytics orchestration for the gate ANPR proof of concept."""

from .video_analyzer import VideoAnalysisConfig, VideoAnalysisResult, analyze_video

__all__ = ["VideoAnalysisConfig", "VideoAnalysisResult", "analyze_video"]
