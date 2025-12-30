/**
 * Video Transcriber - Frontend JavaScript
 */

function transcriber() {
    return {
        // State
        isDragging: false,
        selectedFile: null,
        isUploading: false,
        taskId: null,
        fileName: '',
        status: null,
        progress: '',
        progressDetail: {},
        errorMessage: '',

        // Settings
        language: 'auto',
        modelSize: 'medium',

        // Results
        resultText: '',
        resultLanguage: '',
        segmentsCount: 0,
        segments: [],
        resultDuration: 0,

        // UI State
        activeTab: 'text',
        copiedItem: null,

        // Polling interval
        pollInterval: null,

        /**
         * Handle file drop
         */
        handleDrop(event) {
            this.isDragging = false;
            const files = event.dataTransfer.files;
            if (files.length > 0) {
                this.selectedFile = files[0];
            }
        },

        /**
         * Handle file selection from input
         */
        handleFileSelect(event) {
            const files = event.target.files;
            if (files.length > 0) {
                this.selectedFile = files[0];
            }
        },

        /**
         * Format file size for display
         */
        formatFileSize(bytes) {
            if (!bytes) return '';
            const units = ['B', 'KB', 'MB', 'GB'];
            let unitIndex = 0;
            let size = bytes;

            while (size >= 1024 && unitIndex < units.length - 1) {
                size /= 1024;
                unitIndex++;
            }

            return `${size.toFixed(1)} ${units[unitIndex]}`;
        },

        /**
         * Format duration in seconds to MM:SS or HH:MM:SS
         */
        formatDuration(seconds) {
            if (!seconds) return '00:00';
            const hrs = Math.floor(seconds / 3600);
            const mins = Math.floor((seconds % 3600) / 60);
            const secs = Math.floor(seconds % 60);

            if (hrs > 0) {
                return `${hrs}:${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
            }
            return `${mins}:${secs.toString().padStart(2, '0')}`;
        },

        /**
         * Format timestamp for segments (MM:SS)
         */
        formatTimestamp(seconds) {
            if (seconds === undefined || seconds === null) return '00:00';
            const mins = Math.floor(seconds / 60);
            const secs = Math.floor(seconds % 60);
            return `${mins.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
        },

        /**
         * Copy text to clipboard
         */
        async copyToClipboard(text, itemId) {
            try {
                await navigator.clipboard.writeText(text);
                this.copiedItem = itemId;
                setTimeout(() => {
                    this.copiedItem = null;
                }, 2000);
            } catch (err) {
                console.error('Failed to copy:', err);
            }
        },

        /**
         * Copy single segment with timestamp
         */
        copySegment(segment, index) {
            const text = `[${this.formatTimestamp(segment.start)}] ${segment.text}`;
            this.copyToClipboard(text, 'segment-' + index);
        },

        /**
         * Copy all segments with timestamps
         */
        copyAllSegments() {
            const text = this.segments
                .map(seg => `[${this.formatTimestamp(seg.start)}] ${seg.text}`)
                .join('\n');
            this.copyToClipboard(text, 'all-segments');
        },

        /**
         * Start transcription process
         */
        async startTranscription() {
            if (!this.selectedFile) return;

            this.isUploading = true;
            this.fileName = this.selectedFile.name;

            try {
                // Create form data
                const formData = new FormData();
                formData.append('file', this.selectedFile);
                formData.append('language', this.language);
                formData.append('model_size', this.modelSize);

                // Upload file
                const response = await fetch('/upload', {
                    method: 'POST',
                    body: formData
                });

                if (!response.ok) {
                    const error = await response.json();
                    throw new Error(error.detail || 'Upload failed');
                }

                const data = await response.json();
                this.taskId = data.task_id;
                this.status = 'pending';

                // Start polling for status
                this.startPolling();

            } catch (error) {
                this.status = 'error';
                this.errorMessage = error.message;
            } finally {
                this.isUploading = false;
            }
        },

        /**
         * Start polling for task status
         */
        startPolling() {
            this.pollInterval = setInterval(async () => {
                await this.checkStatus();
            }, 1000);
        },

        /**
         * Stop polling
         */
        stopPolling() {
            if (this.pollInterval) {
                clearInterval(this.pollInterval);
                this.pollInterval = null;
            }
        },

        /**
         * Check task status
         */
        async checkStatus() {
            if (!this.taskId) return;

            try {
                const response = await fetch(`/status/${this.taskId}`);
                const data = await response.json();

                this.status = data.status;
                this.progress = data.progress || '';
                this.progressDetail = data.progress_detail || {};

                if (data.status === 'completed') {
                    this.stopPolling();
                    this.resultText = data.result?.text || '';
                    this.resultLanguage = data.result?.language || 'unknown';
                    this.segmentsCount = data.result?.segments_count || 0;
                    this.segments = data.result?.segments || [];
                    this.resultDuration = data.result?.duration || 0;
                    this.activeTab = 'text';
                }

                if (data.status === 'error') {
                    this.stopPolling();
                    this.errorMessage = data.error || 'Unknown error';
                }

            } catch (error) {
                console.error('Status check failed:', error);
            }
        },

        /**
         * Reset to initial state
         */
        reset() {
            this.stopPolling();
            this.selectedFile = null;
            this.taskId = null;
            this.status = null;
            this.progress = '';
            this.progressDetail = {};
            this.errorMessage = '';
            this.resultText = '';
            this.resultLanguage = '';
            this.segmentsCount = 0;
            this.segments = [];
            this.resultDuration = 0;
            this.fileName = '';
            this.activeTab = 'text';
            this.copiedItem = null;

            // Reset file input
            const fileInput = this.$refs?.fileInput;
            if (fileInput) {
                fileInput.value = '';
            }
        }
    };
}
