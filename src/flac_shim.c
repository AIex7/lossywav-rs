#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <FLAC/export.h>
#include <FLAC/format.h>
#include <FLAC/metadata.h>
#include <FLAC/stream_decoder.h>
#include <FLAC/stream_encoder.h>

#define LW_MAX_CHANNELS 8

typedef struct {
    FLAC__StreamMetadata **blocks;
    size_t count;
    size_t cap;
} LwFlacMeta;

typedef struct {
    uint32_t sample_rate;
    uint32_t channels;
    uint32_t bits_per_sample;
    uint64_t num_samples;
    uint64_t capacity;
    int32_t *samples[LW_MAX_CHANNELS];
    LwFlacMeta *meta;
    int error_code;
} LwFlacAudio;

static void meta_push(LwFlacMeta *m, const FLAC__StreamMetadata *src) {
    if (!m || !src) return;
    if (m->count == m->cap) {
        size_t new_cap = m->cap ? m->cap * 2 : 8;
        FLAC__StreamMetadata **nb = (FLAC__StreamMetadata **)realloc(
            m->blocks, new_cap * sizeof(FLAC__StreamMetadata *)
        );
        if (!nb) return;
        m->blocks = nb;
        m->cap = new_cap;
    }
    FLAC__StreamMetadata *cloned = FLAC__metadata_object_clone(src);
    if (cloned) {
        m->blocks[m->count++] = cloned;
    }
}

void lw_flac_free_meta(void *meta_ptr) {
    LwFlacMeta *m = (LwFlacMeta *)meta_ptr;
    if (!m) return;
    for (size_t i = 0; i < m->count; i++) {
        FLAC__metadata_object_delete(m->blocks[i]);
    }
    free(m->blocks);
    free(m);
}

void *lw_flac_clone_meta(const void *meta_ptr) {
    const LwFlacMeta *src = (const LwFlacMeta *)meta_ptr;
    if (!src) return NULL;
    LwFlacMeta *dst = (LwFlacMeta *)calloc(1, sizeof(LwFlacMeta));
    if (!dst) return NULL;
    for (size_t i = 0; i < src->count; i++) {
        meta_push(dst, src->blocks[i]);
    }
    return dst;
}

static int ensure_capacity(LwFlacAudio *ctx, uint64_t needed, uint32_t channels) {
    if (needed <= ctx->capacity) return 1;
    uint64_t new_cap = ctx->capacity ? ctx->capacity : 65536;
    while (new_cap < needed) {
        new_cap *= 2;
    }
    for (uint32_t c = 0; c < channels; c++) {
        int32_t *nb = (int32_t *)realloc(ctx->samples[c], (size_t)new_cap * sizeof(int32_t));
        if (!nb) {
            ctx->error_code = -10;
            return 0;
        }
        ctx->samples[c] = nb;
    }
    ctx->capacity = new_cap;
    return 1;
}

static void dec_meta_cb(
    const FLAC__StreamDecoder *decoder,
    const FLAC__StreamMetadata *metadata,
    void *client_data
) {
    (void)decoder;
    LwFlacAudio *ctx = (LwFlacAudio *)client_data;
    if (metadata->type == FLAC__METADATA_TYPE_STREAMINFO) {
        ctx->sample_rate = metadata->data.stream_info.sample_rate;
        ctx->channels = metadata->data.stream_info.channels;
        ctx->bits_per_sample = metadata->data.stream_info.bits_per_sample;
        uint64_t total = metadata->data.stream_info.total_samples;
        if (ctx->channels > 0 && ctx->channels <= LW_MAX_CHANNELS && total > 0) {
            ensure_capacity(ctx, total, ctx->channels);
        }
    } else if (
        metadata->type == FLAC__METADATA_TYPE_VORBIS_COMMENT ||
        metadata->type == FLAC__METADATA_TYPE_PICTURE ||
        metadata->type == FLAC__METADATA_TYPE_APPLICATION ||
        metadata->type == FLAC__METADATA_TYPE_CUESHEET
    ) {
        meta_push(ctx->meta, metadata);
    }
}

static FLAC__StreamDecoderWriteStatus dec_write_cb(
    const FLAC__StreamDecoder *decoder,
    const FLAC__Frame *frame,
    const FLAC__int32 *const buffer[],
    void *client_data
) {
    (void)decoder;
    LwFlacAudio *ctx = (LwFlacAudio *)client_data;
    uint32_t bs = frame->header.blocksize;
    uint32_t ch = frame->header.channels;
    if (ch == 0 || ch > LW_MAX_CHANNELS) {
        ctx->error_code = -11;
        return FLAC__STREAM_DECODER_WRITE_STATUS_ABORT;
    }
    if (ctx->channels == 0) {
        ctx->channels = ch;
        ctx->sample_rate = frame->header.sample_rate;
        ctx->bits_per_sample = frame->header.bits_per_sample;
    }
    if (!ensure_capacity(ctx, ctx->num_samples + bs, ch)) {
        return FLAC__STREAM_DECODER_WRITE_STATUS_ABORT;
    }
    for (uint32_t c = 0; c < ch; c++) {
        memcpy(ctx->samples[c] + ctx->num_samples, buffer[c], (size_t)bs * sizeof(int32_t));
    }
    ctx->num_samples += bs;
    return FLAC__STREAM_DECODER_WRITE_STATUS_CONTINUE;
}

static void dec_error_cb(
    const FLAC__StreamDecoder *decoder,
    FLAC__StreamDecoderErrorStatus status,
    void *client_data
) {
    (void)decoder;
    LwFlacAudio *ctx = (LwFlacAudio *)client_data;
    ctx->error_code = -(100 + (int)status);
}

int lw_flac_read_file(
    const char *path,
    uint32_t *out_sr,
    uint32_t *out_ch,
    uint32_t *out_bps,
    uint64_t *out_num_samples,
    int32_t **out_channels,
    void **out_meta
) {
    LwFlacAudio ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.meta = (LwFlacMeta *)calloc(1, sizeof(LwFlacMeta));
    if (!ctx.meta) return -1;

    FLAC__StreamDecoder *dec = FLAC__stream_decoder_new();
    if (!dec) {
        lw_flac_free_meta(ctx.meta);
        return -2;
    }

    FLAC__stream_decoder_set_md5_checking(dec, false);
    FLAC__stream_decoder_set_metadata_respond_all(dec);

    FLAC__StreamDecoderInitStatus init_status = FLAC__stream_decoder_init_file(
        dec, path, dec_write_cb, dec_meta_cb, dec_error_cb, &ctx
    );
    if (init_status != FLAC__STREAM_DECODER_INIT_STATUS_OK) {
        FLAC__stream_decoder_delete(dec);
        lw_flac_free_meta(ctx.meta);
        return -3;
    }

    FLAC__bool ok = FLAC__stream_decoder_process_until_end_of_stream(dec);
    FLAC__stream_decoder_finish(dec);
    FLAC__stream_decoder_delete(dec);

    if (!ok || ctx.error_code != 0) {
        for (uint32_t c = 0; c < LW_MAX_CHANNELS; c++) {
            free(ctx.samples[c]);
        }
        lw_flac_free_meta(ctx.meta);
        return ctx.error_code ? ctx.error_code : -4;
    }

    *out_sr = ctx.sample_rate;
    *out_ch = ctx.channels;
    *out_bps = ctx.bits_per_sample;
    *out_num_samples = ctx.num_samples;
    for (uint32_t c = 0; c < ctx.channels; c++) {
        out_channels[c] = ctx.samples[c];
    }
    *out_meta = ctx.meta;
    return 0;
}

void lw_flac_free_channel_buf(int32_t *ptr) {
    free(ptr);
}

int lw_flac_write_file(
    const char *path,
    uint32_t sample_rate,
    uint32_t channels,
    uint32_t bits_per_sample,
    uint32_t blocksize,
    uint32_t compression_level,
    uint32_t num_threads,
    uint64_t total_samples,
    const int32_t *const *planar_channels,
    const void *meta_ptr
) {
    if (channels == 0 || channels > LW_MAX_CHANNELS) return -1;

    FLAC__StreamEncoder *enc = FLAC__stream_encoder_new();
    if (!enc) return -2;

    FLAC__stream_encoder_set_verify(enc, false);
    FLAC__stream_encoder_set_channels(enc, channels);
    FLAC__stream_encoder_set_bits_per_sample(enc, bits_per_sample);
    FLAC__stream_encoder_set_sample_rate(enc, sample_rate);
    // Important: set_compression_level resets blocksize, so set blocksize AFTER it.
    FLAC__stream_encoder_set_compression_level(enc, compression_level);
    if (blocksize > 0) {
        FLAC__stream_encoder_set_blocksize(enc, blocksize);
    }
    FLAC__stream_encoder_set_total_samples_estimate(enc, total_samples);

#if defined(FLAC_API_VERSION_CURRENT) && FLAC_API_VERSION_CURRENT >= 14
    if (num_threads > 1) {
        FLAC__stream_encoder_set_num_threads(enc, num_threads);
    }
#else
    (void)num_threads;
#endif

    // Clone metadata blocks if provided, because libFLAC borrows the array until finish()
    const LwFlacMeta *meta = (const LwFlacMeta *)meta_ptr;
    if (meta && meta->count > 0) {
        FLAC__stream_encoder_set_metadata(enc, meta->blocks, (unsigned)meta->count);
    }

    FLAC__StreamEncoderInitStatus init_status = FLAC__stream_encoder_init_file(
        enc, path, NULL, NULL
    );
    if (init_status != FLAC__STREAM_ENCODER_INIT_STATUS_OK) {
        FLAC__stream_encoder_delete(enc);
        return -(200 + (int)init_status);
    }

    const uint64_t chunk = blocksize > 0 ? (uint64_t)blocksize * 16 : 8192;
    uint64_t pos = 0;
    const FLAC__int32 *ptrs[LW_MAX_CHANNELS];

    while (pos < total_samples) {
        uint64_t rem = total_samples - pos;
        uint32_t n = (uint32_t)(rem < chunk ? rem : chunk);
        for (uint32_t c = 0; c < channels; c++) {
            ptrs[c] = planar_channels[c] + pos;
        }
        if (!FLAC__stream_encoder_process(enc, ptrs, n)) {
            FLAC__stream_encoder_finish(enc);
            FLAC__stream_encoder_delete(enc);
            return -5;
        }
        pos += n;
    }

    FLAC__bool ok = FLAC__stream_encoder_finish(enc);
    FLAC__stream_encoder_delete(enc);
    return ok ? 0 : -6;
}
