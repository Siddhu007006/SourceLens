"use client";
import { Play, Pause, Square } from "lucide-react";
export default function VoiceControlBar({ isPlaying, isPaused, onPlay, onPause, onStop }: {
    isPlaying: boolean;
    isPaused: boolean;
    onPlay: () => void;
    onPause: () => void;
    onStop: () => void;
}) {
    return <div className="sl-voice-bar" aria-label="Answer playback">{isPlaying && !isPaused ? <button type="button" className="text-button" onClick={onPause} aria-label="Pause playback"><Pause size={14}/> Pause</button> : <button type="button" className="text-button" onClick={onPlay} aria-label={isPaused ? "Resume playback" : "Play answer"}><Play size={14}/> {isPaused ? "Resume" : "Speak"}</button>}{(isPlaying || isPaused) && <button type="button" className="text-button" onClick={onStop} aria-label="Stop playback"><Square size={13}/> Stop</button>}</div>;
}