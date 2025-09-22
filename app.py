import os
import uuid
from flask import Flask, request, render_template, jsonify, send_from_directory
from moviepy.editor import VideoFileClip, concatenate_videoclips
import whisper
import easyocr
import numpy as np
import math

# Konfigurasi Flask
app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
PROCESSED_FOLDER = 'processed'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['PROCESSED_FOLDER'] = PROCESSED_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_FOLDER, exist_ok=True)

# Muat model AI sekali saat aplikasi dimulai untuk efisiensi
print("Memuat model AI Whisper...")
whisper_model = whisper.load_model("base")
print("Model AI Whisper berhasil dimuat.")

print("Memuat model OCR (EasyOCR)...")
ocr_reader = easyocr.Reader(['id', 'en'])
print("Model OCR berhasil dimuat.")


def merge_timestamps(timestamps, buffer=2.0):
    """Fungsi untuk menggabungkan timestamp yang tumpang tindih atau berdekatan."""
    if not timestamps:
        return []
    timestamps.sort(key=lambda x: x[0])
    merged = []
    current_start, current_end = timestamps[0]
    for next_start, next_end in timestamps[1:]:
        if next_start <= current_end + buffer:
            current_end = max(current_end, next_end)
        else:
            merged.append((current_start, current_end))
            current_start, current_end = next_start, next_end
    merged.append((current_start, current_end))
    return merged


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/process', methods=['POST'])
def process_video():
    operation = request.form.get('operation')
    if not operation:
        return jsonify({'error': 'Operasi tidak ditentukan!'}), 400
        
    try:
        if operation == 'trim':
            video_file = request.files['video']
            start_time = float(request.form['start_time'])
            end_time = float(request.form['end_time'])
            original_filename = str(uuid.uuid4()) + os.path.splitext(video_file.filename)[1]
            original_path = os.path.join(app.config['UPLOAD_FOLDER'], original_filename)
            video_file.save(original_path)
            with VideoFileClip(original_path) as clip:
                sub_clip = clip.subclip(start_time, end_time)
                processed_filename = "trimmed_" + original_filename
                processed_path = os.path.join(app.config['PROCESSED_FOLDER'], processed_filename)
                sub_clip.write_videofile(processed_path, codec="libx264")
            os.remove(original_path)
            return jsonify({'success': True, 'filename': processed_filename})

        elif operation == 'merge':
            video_files = request.files.getlist('videos')
            clips, temp_files = [], []
            for video_file in video_files:
                original_filename = str(uuid.uuid4()) + os.path.splitext(video_file.filename)[1]
                original_path = os.path.join(app.config['UPLOAD_FOLDER'], original_filename)
                video_file.save(original_path)
                temp_files.append(original_path)
                clips.append(VideoFileClip(original_path))
            final_clip = concatenate_videoclips(clips)
            processed_filename = "merged_" + str(uuid.uuid4()) + ".mp4"
            processed_path = os.path.join(app.config['PROCESSED_FOLDER'], processed_filename)
            final_clip.write_videofile(processed_path, codec="libx264")
            for clip in clips: clip.close()
            for f in temp_files: os.remove(f)
            return jsonify({'success': True, 'filename': processed_filename})

        elif operation == 'smart_cut':
            video_file = request.files['video']
            descriptions = request.form['descriptions'].strip().split('\n')
            original_filename = str(uuid.uuid4()) + os.path.splitext(video_file.filename)[1]
            original_path = os.path.join(app.config['UPLOAD_FOLDER'], original_filename)
            video_file.save(original_path)
            clips_to_combine = []
            with VideoFileClip(original_path) as video:
                for line in descriptions:
                    if not line: continue
                    parts = line.split(',')
                    start, end = float(parts[0]), float(parts[1])
                    clips_to_combine.append(video.subclip(start, end))
            if not clips_to_combine:
                 return jsonify({'error': 'Tidak ada segmen valid untuk dipotong.'}), 400
            final_clip = concatenate_videoclips(clips_to_combine)
            processed_filename = "smartcut_" + original_filename
            processed_path = os.path.join(app.config['PROCESSED_FOLDER'], processed_filename)
            final_clip.write_videofile(processed_path, codec="libx264")
            final_clip.close()
            os.remove(original_path)
            return jsonify({'success': True, 'filename': processed_filename})

        elif operation == 'ai_search':
            video_file = request.files['video']
            keyword = request.form['keyword'].lower()
            if not video_file or not keyword:
                return jsonify({'error': 'Video dan kata kunci harus diisi!'}), 400

            original_filename = str(uuid.uuid4()) + os.path.splitext(video_file.filename)[1]
            video_path = os.path.join(app.config['UPLOAD_FOLDER'], original_filename)
            video_file.save(video_path)

            all_timestamps = []
            
            try:
                # Buka video hanya sekali untuk semua proses
                with VideoFileClip(video_path) as video:
                    video_duration = video.duration
                    
                    # --- JALUR 1: PENCARIAN AUDIO DENGAN WHISPER ---
                    print("--- Memulai Jalur Pencarian Audio ---")
                    if video.audio is None:
                        print("Peringatan: Video tidak memiliki audio.")
                    else:
                        audio_path = os.path.join(app.config['UPLOAD_FOLDER'], "temp_audio.mp3")
                        # INI BAGIAN YANG SUDAH DIPERBAIKI
                        video.audio.write_audiofile(audio_path, logger=None)
                        result = whisper_model.transcribe(audio_path)
                        for seg in result.get('segments', []):
                            if keyword in seg['text'].lower():
                                all_timestamps.append((seg['start'], seg['end']))
                        os.remove(audio_path)
                    print(f"Pencarian audio selesai.")

                    # --- JALUR 2: PENCARIAN VISUAL DENGAN OCR ---
                    print("--- Memulai Jalur Pencarian Visual (OCR) ---")
                    # Analisis 1 frame per 2 detik untuk mempercepat
                    for t in range(0, int(video_duration), 2):
                        print(f"  > Menganalisis frame di detik ke-{t} dari {int(video_duration)}...")
                        frame = video.get_frame(t)
                        results = ocr_reader.readtext(frame)
                        for (bbox, text, prob) in results:
                            if keyword in text.lower():
                                all_timestamps.append((max(0, t - 1), t + 2))
                                break
                    print(f"Pencarian OCR selesai.")

                    # --- PENGGABUNGAN HASIL DAN PEMOTONGAN ---
                    if not all_timestamps:
                        return jsonify({'error': f"Kata kunci '{keyword}' tidak ditemukan dalam video."}), 400

                    final_timestamps = merge_timestamps(all_timestamps)
                    print(f"Timestamp setelah digabung: {final_timestamps}")
                    
                    print("Memotong video...")
                    clips_to_combine = []
                    for start, end in final_timestamps:
                        safe_end = min(end, video_duration)
                        if start < video_duration:
                            clips_to_combine.append(video.subclip(start, safe_end))

                    if not clips_to_combine:
                        return jsonify({'error': 'Gagal membuat klip video dari timestamp.'}), 400

                    final_clip = concatenate_videoclips(clips_to_combine)
                    processed_filename_base = f"searched_{keyword.replace(' ', '_')}_{str(uuid.uuid4())}"
                    processed_filename = f"{processed_filename_base}.mp4"
                    processed_path = os.path.join(app.config['PROCESSED_FOLDER'], processed_filename)
                    final_clip.write_videofile(processed_path, codec="libx264")
                    final_clip.close()
                    print("Proses pencarian cerdas selesai.")
                    return jsonify({'success': True, 'filename': processed_filename})

            finally:
                # Blok ini akan selalu berjalan, memastikan file asli dihapus
                if os.path.exists(video_path):
                    os.remove(video_path)

    except Exception as e:
        print(f"Error: {e}")
        temp_video = locals().get('video_path')
        if temp_video and os.path.exists(temp_video):
            os.remove(temp_video)
        return jsonify({'error': f'Terjadi kesalahan tak terduga: {str(e)}'}), 500

@app.route('/download/<filename>')
def download_file(filename):
    return send_from_directory(app.config['PROCESSED_FOLDER'], filename, as_attachment=True)
    
@app.route('/preview/<filename>')
def preview_file(filename):
    return send_from_directory(app.config['PROCESSED_FOLDER'], filename)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)