from app.util.urls import find_youtube_ids, find_urls


def test_find_youtube_ids():
    text = "watch https://www.youtube.com/watch?v=abc123XYZ_- now"
    assert "abc123XYZ_-" in find_youtube_ids(text)
    assert "dQw4w9WgXcQ" in find_youtube_ids("see https://youtu.be/dQw4w9WgXcQ")


def test_find_urls():
    urls = find_urls("docs at https://example.com/page and http://t.co/x")
    assert "https://example.com/page" in urls
    assert "http://t.co/x" in urls
