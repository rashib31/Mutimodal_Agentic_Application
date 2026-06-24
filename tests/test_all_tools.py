def test_all_tools_registered():
    from app.tools.all_tools import registry

    names = set(registry.names())
    assert {
        "parse_pdf",
        "ocr_image",
        "transcribe_audio",
        "get_artifact_text",
        "fetch_youtube_transcript",
        "fetch_url",
        "summarize",
        "analyze_sentiment",
        "explain_code",
    } <= names
