"use client";

import { useState, useEffect } from "react";
import { Settings, X } from "lucide-react";

type VoiceSettingsProps = {
  onLanguageChange?: (lang: string) => void;
  onVoiceChange?: (voice: SpeechSynthesisVoice | null) => void;
};

export default function VoiceSettings({ onLanguageChange, onVoiceChange }: VoiceSettingsProps) {
  const [isOpen, setIsOpen] = useState(false);
  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);
  const [selectedLanguage, setSelectedLanguage] = useState("en-IN");
  const [selectedVoice, setSelectedVoice] = useState<string>("");
  const [isSupported, setIsSupported] = useState(false);

  useEffect(() => {
    // Check browser support after mount
    if (typeof window !== "undefined") {
      const w = window as Window & {SpeechRecognition?: unknown; webkitSpeechRecognition?: unknown};
      setIsSupported(Boolean(w.SpeechRecognition || w.webkitSpeechRecognition || "speechSynthesis" in window));
      if (!("speechSynthesis" in window)) return;

      const loadVoices = () => {
        const availableVoices = window.speechSynthesis.getVoices();
        setVoices(availableVoices);

        // Try to find a default voice for the selected language
        const defaultVoice = availableVoices.find(v => v.lang.startsWith(selectedLanguage));
        if (defaultVoice) {
          setSelectedVoice(current => {
            const chosen = availableVoices.find(v => v.name === current && v.lang.startsWith(selectedLanguage.split("-")[0]));
            return chosen?.name ?? defaultVoice.name;
          });
        }
      };

      loadVoices();
      window.speechSynthesis.onvoiceschanged = loadVoices;

      return () => {
        window.speechSynthesis.onvoiceschanged = null;
      };
    }
  }, [selectedLanguage]);

  useEffect(() => {
    onVoiceChange?.(voices.find(v => v.name === selectedVoice) ?? null);
  }, [voices, selectedVoice, onVoiceChange]);

  const supportedLanguages = [
    { code: "en-US", label: "English (US)" },
    { code: "en-GB", label: "English (UK)" },
    { code: "en-IN", label: "English (India)" },
    { code: "en-AU", label: "English (Australia)" },
    { code: "es-ES", label: "Spanish" },
    { code: "fr-FR", label: "French" },
    { code: "de-DE", label: "German" },
    { code: "it-IT", label: "Italian" },
    { code: "pt-BR", label: "Portuguese" },
    { code: "hi-IN", label: "Hindi" },
    { code: "zh-CN", label: "Chinese" },
    { code: "ja-JP", label: "Japanese" },
  ];

  const handleLanguageChange = (lang: string) => {
    setSelectedLanguage(lang);
    setSelectedVoice("");
    onVoiceChange?.(null);
    onLanguageChange?.(lang);
  };

  const handleVoiceChange = (voiceName: string) => {
    setSelectedVoice(voiceName);
    const voice = voices.find(v => v.name === voiceName) || null;
    onVoiceChange?.(voice);
  };

  const filteredVoices = voices.filter(v => v.lang.startsWith(selectedLanguage.split("-")[0]));

  // Always render the container for consistent SSR/CSR
  if (!isSupported) {
    return null;
  }

  return (
    <div className="voice-settings-container">
      <button type="button"
        className="icon-button"
        onClick={() => setIsOpen(!isOpen)}
        title="Voice settings"
        aria-label="Voice settings"
      >
        <Settings size={16} />
      </button>

      {isOpen && (
        <>
          <div className="settings-overlay" onClick={() => setIsOpen(false)} />
          <div className="settings-panel">
            <div className="settings-header">
              <h3>Voice Settings</h3>
              <button type="button" className="icon-button" onClick={() => setIsOpen(false)} aria-label="Close">
                <X size={18} />
              </button>
            </div>

            <div className="settings-content">
              <div className="setting-group">
                <label htmlFor="recognition-lang">Recognition Language</label>
                <select
                  id="recognition-lang"
                  value={selectedLanguage}
                  onChange={(e) => handleLanguageChange(e.target.value)}
                >
                  {supportedLanguages.map((lang) => (
                    <option key={lang.code} value={lang.code}>
                      {lang.label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="setting-group">
                <label htmlFor="synthesis-voice">Synthesis Voice</label>
                <select
                  id="synthesis-voice"
                  value={selectedVoice}
                  onChange={(e) => handleVoiceChange(e.target.value)}
                  disabled={filteredVoices.length === 0}
                >
                  {filteredVoices.length === 0 ? (
                    <option>No voices available</option>
                  ) : (
                    filteredVoices.map((voice) => (
                      <option key={voice.name} value={voice.name}>
                        {voice.name} ({voice.lang})
                      </option>
                    ))
                  )}
                </select>
                <p className="setting-hint">
                  {filteredVoices.length} voice{filteredVoices.length !== 1 ? "s" : ""} available for {selectedLanguage}
                </p>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}