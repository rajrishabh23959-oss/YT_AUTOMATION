# Agent Chat-Link Workflow

Whenever the user pastes a YouTube or video URL in chat, execute the full zero-touch pipeline immediately **without asking for confirmation**:

```powershell
.\.venv\Scripts\python.exe main.py --url "<URL>"
```

After the command completes:
1. Query `state.db` (`queued_shorts` / `upload_history`) or read `logs/automation.log` to collect the exact results.
2. Report back:
   - Each generated Short's **title**
   - Its **scheduled IST publish time** (`slot_date_ist` + `slot_time_ist` IST)
   - Its **YouTube Shorts URL** (`https://youtube.com/shorts/<youtube_video_id>`)
