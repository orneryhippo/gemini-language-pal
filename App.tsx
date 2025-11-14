import React, { useState, useRef, useCallback, useEffect } from 'react';
import { GoogleGenAI, Modality } from "@google/genai";
import type { LiveSession, LiveServerMessage, Blob } from '@google/genai';
import { AppState, TranscriptMessage } from './types';
import { MicrophoneIcon, StopIcon, SpinnerIcon } from './components/Icons';

// --- Helper Functions for Audio Processing ---
function encode(bytes: Uint8Array): string {
    let binary = '';
    const len = bytes.byteLength;
    for (let i = 0; i < len; i++) {
        binary += String.fromCharCode(bytes[i]);
    }
    return btoa(binary);
}

function decode(base64: string): Uint8Array {
    const binaryString = atob(base64);
    const len = binaryString.length;
    const bytes = new Uint8Array(len);
    for (let i = 0; i < len; i++) {
        bytes[i] = binaryString.charCodeAt(i);
    }
    return bytes;
}

async function decodeAudioData(
    data: Uint8Array,
    ctx: AudioContext,
    sampleRate: number,
    numChannels: number,
): Promise<AudioBuffer> {
    const dataInt16 = new Int16Array(data.buffer);
    const frameCount = dataInt16.length / numChannels;
    const buffer = ctx.createBuffer(numChannels, frameCount, sampleRate);

    for (let channel = 0; channel < numChannels; channel++) {
        const channelData = buffer.getChannelData(channel);
        for (let i = 0; i < frameCount; i++) {
            channelData[i] = dataInt16[i * numChannels + channel] / 32768.0;
        }
    }
    return buffer;
}

function createBlob(data: Float32Array): Blob {
    const l = data.length;
    const int16 = new Int16Array(l);
    for (let i = 0; i < l; i++) {
        int16[i] = data[i] * 32768;
    }
    return {
        data: encode(new Uint8Array(int16.buffer)),
        mimeType: 'audio/pcm;rate=16000',
    };
}

// --- UI Components ---

const LanguageSelector: React.FC<{
  selectedLanguage: string;
  onLanguageChange: (lang: string) => void;
  disabled: boolean;
}> = ({ selectedLanguage, onLanguageChange, disabled }) => {
  const languages = ['Spanish', 'French', 'German', 'Japanese', 'Italian', 'Mandarin'];
  return (
    <div className="relative">
      <select
        value={selectedLanguage}
        onChange={(e) => onLanguageChange(e.target.value)}
        disabled={disabled}
        className="bg-gray-700 border border-gray-600 text-white text-sm rounded-lg focus:ring-blue-500 focus:border-blue-500 block w-full p-2.5 appearance-none disabled:opacity-50"
      >
        {languages.map((lang) => (
          <option key={lang} value={lang}>
            {lang}
          </option>
        ))}
      </select>
       <div className="pointer-events-none absolute inset-y-0 right-0 flex items-center px-2 text-gray-400">
        <svg className="fill-current h-4 w-4" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20"><path d="M9.293 12.95l.707.707L15.657 8l-1.414-1.414L10 10.828 5.757 6.586 4.343 8z"/></svg>
      </div>
    </div>
  );
};

const TranscriptDisplay: React.FC<{ transcript: TranscriptMessage[] }> = ({ transcript }) => {
    const endOfMessagesRef = useRef<HTMLDivElement | null>(null);

    useEffect(() => {
        endOfMessagesRef.current?.scrollIntoView({ behavior: 'smooth' });
    }, [transcript]);

    return (
        <div className="flex-grow p-4 space-y-4 overflow-y-auto">
            {transcript.map((msg) => (
                <div key={msg.id} className={`flex items-end gap-2 ${msg.speaker === 'user' ? 'justify-end' : 'justify-start'}`}>
                    {msg.speaker === 'model' && <div className="w-8 h-8 rounded-full bg-blue-500 flex-shrink-0"></div>}
                    <div className={`max-w-xs md:max-w-md lg:max-w-2xl px-4 py-2 rounded-2xl ${msg.speaker === 'user' ? 'bg-indigo-600 rounded-br-none' : 'bg-gray-700 rounded-bl-none'} ${!msg.isFinal ? 'opacity-70' : ''}`}>
                        <p className="text-white">{msg.text}</p>
                    </div>
                </div>
            ))}
            <div ref={endOfMessagesRef} />
        </div>
    );
};

const StatusIndicator: React.FC<{ state: AppState, error?: string | null }> = ({ state, error }) => {
    const statusMap: Record<AppState, string> = {
        [AppState.IDLE]: 'Tap to start practicing',
        [AppState.CONNECTING]: 'Connecting...',
        [AppState.CONNECTED]: 'Listening...',
        [AppState.PROCESSING]: 'Alex is speaking...',
        [AppState.ERROR]: `Error: ${error || 'An unknown error occurred.'}`,
    };

    return <p className="text-center text-gray-400 text-sm h-5">{statusMap[state]}</p>;
};

const MicButton: React.FC<{ state: AppState; onClick: () => void }> = ({ state, onClick }) => {
    const isConnecting = state === AppState.CONNECTING;
    const isRecording = state === AppState.CONNECTED || state === AppState.PROCESSING;

    const buttonClass = isRecording 
        ? "bg-red-500 hover:bg-red-600" 
        : "bg-indigo-600 hover:bg-indigo-700";
    
    const ringClass = state === AppState.CONNECTED ? "ring-4 ring-offset-4 ring-offset-gray-800 ring-blue-500 animate-pulse" : "";

    return (
        <button
            onClick={onClick}
            disabled={isConnecting}
            className={`relative w-20 h-20 rounded-full flex items-center justify-center text-white transition-all duration-300 focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-offset-gray-900 focus:ring-white disabled:opacity-50 ${buttonClass} ${ringClass}`}
        >
            {isConnecting && <SpinnerIcon className="w-10 h-10 animate-spin" />}
            {!isConnecting && isRecording && <StopIcon className="w-8 h-8" />}
            {!isConnecting && !isRecording && <MicrophoneIcon className="w-8 h-8" />}
        </button>
    );
};

// --- Main App Component ---

const App: React.FC = () => {
    const [appState, setAppState] = useState<AppState>(AppState.IDLE);
    const [selectedLanguage, setSelectedLanguage] = useState<string>('Spanish');
    const [transcript, setTranscript] = useState<TranscriptMessage[]>([]);
    const [errorMessage, setErrorMessage] = useState<string | null>(null);

    const sessionPromiseRef = useRef<Promise<LiveSession> | null>(null);
    const inputAudioContextRef = useRef<AudioContext | null>(null);
    const outputAudioContextRef = useRef<AudioContext | null>(null);
    const scriptProcessorRef = useRef<ScriptProcessorNode | null>(null);
    const mediaStreamSourceRef = useRef<MediaStreamAudioSourceNode | null>(null);
    const mediaStreamRef = useRef<MediaStream | null>(null);
    const nextStartTimeRef = useRef<number>(0);
    const sourcesRef = useRef<Set<AudioBufferSourceNode>>(new Set());
    const currentInputTranscriptionRef = useRef('');
    const currentOutputTranscriptionRef = useRef('');

    const systemInstruction = `You are a friendly and patient language tutor for a language learner. Your name is Alex. Converse with the user in ${selectedLanguage} to help them practice. Keep your sentences relatively simple at first and gradually increase complexity. Gently correct any significant mistakes the user makes.`;

    const cleanupAudio = useCallback(() => {
        scriptProcessorRef.current?.disconnect();
        scriptProcessorRef.current = null;
        mediaStreamSourceRef.current?.disconnect();
        mediaStreamSourceRef.current = null;
        inputAudioContextRef.current?.close().catch(console.error);
        inputAudioContextRef.current = null;
        outputAudioContextRef.current?.close().catch(console.error);
        outputAudioContextRef.current = null;
        mediaStreamRef.current?.getTracks().forEach(track => track.stop());
        mediaStreamRef.current = null;
        
        sourcesRef.current.forEach(source => {
            try {
                source.stop();
            } catch (e) {
                // Ignore errors from stopping already-stopped sources
            }
        });
        sourcesRef.current.clear();
        nextStartTimeRef.current = 0;
    }, []);

    const stopSession = useCallback(() => {
        sessionPromiseRef.current?.then(session => {
            session.close();
        }).catch(e => console.error("Error closing session:", e));
        sessionPromiseRef.current = null;

        cleanupAudio();
        setAppState(AppState.IDLE);
        // Do not clear transcript to allow user to review it.
    }, [cleanupAudio]);
    
    useEffect(() => {
        return () => {
            stopSession();
        };
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    const startSession = useCallback(async () => {
        setTranscript([]); // Clear previous conversation
        setAppState(AppState.CONNECTING);
        setErrorMessage(null);

        try {
            const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });
            sessionPromiseRef.current = ai.live.connect({
                model: 'gemini-2.5-flash-native-audio-preview-09-2025',
                callbacks: {
                    onopen: () => {
                        setupMicrophone();
                    },
                    onmessage: (message: LiveServerMessage) => {
                        if (message.serverContent?.inputTranscription) {
                            const text = message.serverContent.inputTranscription.text;
                            currentInputTranscriptionRef.current += text;
                            setTranscript(prev => {
                                const last = prev[prev.length - 1];
                                if (last?.speaker === 'user') {
                                    last.text = currentInputTranscriptionRef.current;
                                    last.isFinal = false;
                                    return [...prev.slice(0, -1), last];
                                }
                                return [...prev, { id: Date.now(), speaker: 'user', text: currentInputTranscriptionRef.current, isFinal: false }];
                            });
                        }

                        if (message.serverContent?.outputTranscription) {
                            setAppState(AppState.PROCESSING);
                            const text = message.serverContent.outputTranscription.text;
                            currentOutputTranscriptionRef.current += text;
                             setTranscript(prev => {
                                const last = prev[prev.length - 1];
                                if (last?.speaker === 'model') {
                                    last.text = currentOutputTranscriptionRef.current;
                                    last.isFinal = false;
                                    return [...prev.slice(0, -1), last];
                                }
                                return [...prev, { id: Date.now(), speaker: 'model', text: currentOutputTranscriptionRef.current, isFinal: false }];
                            });
                        }

                        if (message.serverContent?.turnComplete) {
                            setAppState(AppState.CONNECTED);
                             setTranscript(prev => prev.map(msg => ({ ...msg, isFinal: true })));
                            currentInputTranscriptionRef.current = '';
                            currentOutputTranscriptionRef.current = '';
                        }
                        
                        const base64Audio = message.serverContent?.modelTurn?.parts[0]?.inlineData?.data;
                        if (base64Audio) {
                            const audioBytes = decode(base64Audio);
                            // FIX: Cast window to `any` to support `webkitAudioContext` for Safari compatibility.
                            outputAudioContextRef.current = outputAudioContextRef.current || new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: 24000 });
                            
                            decodeAudioData(audioBytes, outputAudioContextRef.current, 24000, 1).then(audioBuffer => {
                                if (!outputAudioContextRef.current) return;
                                const currentTime = outputAudioContextRef.current.currentTime;
                                nextStartTimeRef.current = Math.max(nextStartTimeRef.current, currentTime);

                                const source = outputAudioContextRef.current.createBufferSource();
                                source.buffer = audioBuffer;
                                source.connect(outputAudioContextRef.current.destination);
                                source.start(nextStartTimeRef.current);
                                
                                nextStartTimeRef.current += audioBuffer.duration;
                                sourcesRef.current.add(source);
                                source.onended = () => {
                                    sourcesRef.current.delete(source);
                                };
                            });
                        }
                    },
                    onerror: (e: ErrorEvent) => {
                        console.error('Session error:', e);
                        setErrorMessage(e.message || "An unknown connection error occurred.");
                        setAppState(AppState.ERROR);
                        stopSession();
                    },
                    onclose: () => {
                       // Session is closed by us, no need to do anything here
                    },
                },
                config: {
                    responseModalities: [Modality.AUDIO],
                    inputAudioTranscription: {},
                    outputAudioTranscription: {},
                    systemInstruction,
                    speechConfig: {
                        voiceConfig: { prebuiltVoiceConfig: { voiceName: 'Zephyr' } },
                    },
                },
            });

        } catch (error) {
            console.error('Failed to start session:', error);
            const message = error instanceof Error ? error.message : "Failed to initialize session.";
            setErrorMessage(message);
            setAppState(AppState.ERROR);
        }
    }, [stopSession, systemInstruction]);
    
    const setupMicrophone = useCallback(async () => {
        try {
            mediaStreamRef.current = await navigator.mediaDevices.getUserMedia({ audio: true });
            
            // FIX: Cast window to `any` to support `webkitAudioContext` for Safari compatibility.
            inputAudioContextRef.current = new (window.AudioContext || (window as any).webkitAudioContext)({ sampleRate: 16000 });
            scriptProcessorRef.current = inputAudioContextRef.current.createScriptProcessor(4096, 1, 1);
            mediaStreamSourceRef.current = inputAudioContextRef.current.createMediaStreamSource(mediaStreamRef.current);

            scriptProcessorRef.current.onaudioprocess = (audioProcessingEvent) => {
                const inputData = audioProcessingEvent.inputBuffer.getChannelData(0);
                const pcmBlob = createBlob(inputData);
                sessionPromiseRef.current?.then((session) => {
                    session.sendRealtimeInput({ media: pcmBlob });
                });
            };

            mediaStreamSourceRef.current.connect(scriptProcessorRef.current);
            scriptProcessorRef.current.connect(inputAudioContextRef.current.destination);
            setAppState(AppState.CONNECTED);

        } catch (error) {
            console.error('Microphone setup failed:', error);
            const message = error instanceof Error ? error.message : "Could not access microphone.";
            setErrorMessage(message);
            setAppState(AppState.ERROR);
            stopSession();
        }
    }, [stopSession]);

    const toggleConversation = () => {
        if (appState === AppState.IDLE || appState === AppState.ERROR) {
            startSession();
        } else {
            stopSession();
        }
    };

    return (
        <div className="h-screen w-screen bg-gray-900 text-white flex flex-col font-sans">
            <header className="flex items-center justify-between p-4 border-b border-gray-700">
                <h1 className="text-xl font-bold text-gray-200">
                    <span className="text-indigo-400">Gemini</span> Language Pal
                </h1>
                <LanguageSelector
                    selectedLanguage={selectedLanguage}
                    onLanguageChange={setSelectedLanguage}
                    disabled={appState !== AppState.IDLE}
                />
            </header>

            <main className="flex-grow flex flex-col overflow-hidden">
                {transcript.length === 0 ? (
                    <div className="flex-grow flex flex-col items-center justify-center text-center p-4">
                        <div className="w-24 h-24 rounded-full bg-gray-800 flex items-center justify-center mb-4">
                            <MicrophoneIcon className="w-12 h-12 text-gray-500" />
                        </div>
                        <h2 className="text-2xl font-semibold text-gray-300">Welcome!</h2>
                        <p className="text-gray-400 mt-2 max-w-sm">
                            Select a language and tap the microphone button below to start your practice conversation with Alex, your AI language partner.
                        </p>
                    </div>
                ) : (
                    <TranscriptDisplay transcript={transcript} />
                )}
            </main>

            <footer className="flex flex-col items-center justify-center p-4 sm:p-6 bg-gray-900/80 backdrop-blur-sm border-t border-gray-800">
                <StatusIndicator state={appState} error={errorMessage} />
                <div className="mt-2">
                    <MicButton state={appState} onClick={toggleConversation} />
                </div>
            </footer>
        </div>
    );
};

export default App;
