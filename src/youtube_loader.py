from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config import CHUNK_SIZE, CHUNK_OVERLAP

def extract_video_id(url: str) -> str:
    # basically extracts a video ID from youtube url or returns as is if already an ID
    if "youtube.com/watch?v=" in url:
        return url.split("v=")[1].split("&")[0]
    elif "youtu.be/" in url:
        return url.split("youtu.be/")[1].split("?")[0]
    else:
        return url.strip() # this is asssuming already the video id is provided

def get_transcript(video_id: str) -> str:
    # this gets the transcript from youtube and returns as plain text
    try:
        transcript_list = YouTubeTranscriptApi().fetch(video_id)
        transcript = " ".join(chunk.text for chunk in transcript_list)
        return transcript

    except TranscriptsDisabled:
        raise ValueError(f"No captions available for video: {video_id}")
    except Exception as e:
        raise ValueError(f"Could not fetch transcript: {str(e)}")

def get_chunks(url: str) -> list:
    # given some youtube url, return transcript which is split into chunks

    video_id = extract_video_id(url)
    transcript = get_transcript(video_id)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size = CHUNK_SIZE,
        chunk_overlap = CHUNK_OVERLAP
    )
    
    chunks = splitter.create_documents(
        texts=[transcript],
        metadatas=[{"video_id": video_id, "source": url}]
    )

    return chunks
