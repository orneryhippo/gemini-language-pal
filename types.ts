export enum AppState {
  IDLE = 'idle',
  CONNECTING = 'connecting',
  CONNECTED = 'connected', // Listening
  PROCESSING = 'processing', // Model speaking or thinking
  ERROR = 'error',
}

export interface TranscriptMessage {
  id: number;
  speaker: 'user' | 'model';
  text: string;
  isFinal: boolean;
}
