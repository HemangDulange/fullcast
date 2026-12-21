export interface Health {
  version: string;
  free_ram_gb: number;
  default_mode: "low" | "fast";
  emotions: string[];
  strong_emotion_available: boolean;
  strong_emotion_modes: string[];
  strong_emotion_settings: string[];
  strong_emotion_reason: string;
  watermark_enabled: boolean;
  models: Record<string, boolean>;
}

export interface ProjectMeta {
  id: string;
  title: string;
  author: string;
  chapters: number;
  paragraphs: number;
  lines: number;
  expressiveness: number;
  mode: "low" | "fast";
  created: string;
  exports: Record<string, string>;
}

export interface VoiceInfo {
  id: string;
  gender: string;
  accent: string;
  pitch: number;
  pace: number;
  is_blend: boolean;
}

export interface CastRole {
  name: string;
  aliases: string[];
  gender: string;
  age: string;
  manner: string[];
  lines: number;
  voice: string;
  evidence: string[];
  reason: string;
  chosen_by: string;
  active: boolean;
}

export interface LineItem {
  index: number;
  quote: number;
  chapter: number;
  text: string;
  speaker: string;
  confidence: number;
  confirmed: boolean;
  emotion: string;
  strength: number;
}

export interface TimingItem {
  piece: number;
  quote: number | null;
  speaker: number | null;
  start: number;
  end: number;
}

export interface JobStatus {
  status: string;
  stage: string;
  done: number;
  total: number;
  eta_seconds?: number | null;
  mode?: string;
  error?: string | null;
}
