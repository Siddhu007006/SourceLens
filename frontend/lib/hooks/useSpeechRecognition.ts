"use client";

import { useCallback, useRef, useState } from "react";

type SpeechResult = { 0: { transcript: string }; isFinal: boolean };
type SpeechRecognitionLike = {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onresult: ((event: { results: ArrayLike<SpeechResult> }) => void) | null;
  onerror: ((event: { error: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
};
type SpeechWindow = Window & {
  SpeechRecognition?: new () => SpeechRecognitionLike;
  webkitSpeechRecognition?: new () => SpeechRecognitionLike;
};

export function useSpeechRecognition() {
  const [isListening, setIsListening] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const recognition = useRef<SpeechRecognitionLike | null>(null);

  const startListening = useCallback((onTranscript: (text: string) => void) => {
    if (recognition.current) recognition.current.stop();

    const speechWindow = window as SpeechWindow;
    const SpeechRecognition = speechWindow.SpeechRecognition ?? speechWindow.webkitSpeechRecognition;

    if (!SpeechRecognition) {
      setError("Speech recognition not supported");
      return;
    }

    const instance = new SpeechRecognition();
    instance.lang = "en-US";
    instance.continuous = false;
    instance.interimResults = false;

    instance.onresult = (event) => {
      const transcript = Array.from(event.results)
        .map((r) => r[0].transcript)
        .join(" ")
        .trim();
      if (transcript) onTranscript(transcript);
    };

    instance.onerror = (event) => {
      setError(event.error);
      setIsListening(false);
    };

    instance.onend = () => setIsListening(false);

    recognition.current = instance;
    setIsListening(true);
    setError(null);
    try {
      instance.start();
    } catch {
      setError("Failed to start");
      setIsListening(false);
    }
  }, []);

  const stopListening = useCallback(() => {
    recognition.current?.stop();
    setIsListening(false);
  }, []);

  return { isListening, error, startListening, stopListening };
}