<script setup lang="ts">
import { ref } from 'vue'
import { FileUp } from 'lucide-vue-next'

const props = defineProps<{
  busy: boolean
  mode?: 'questions' | 'material' | 'knowledge'
}>()

const emit = defineEmits<{
  file: [file: File]
}>()

const dragging = ref(false)

function onInput(event: Event) {
  const input = event.target as HTMLInputElement
  const file = input.files?.[0]
  if (file) emit('file', file)
  input.value = ''
}

function onDrop(event: DragEvent) {
  dragging.value = false
  if (props.busy) return
  const file = event.dataTransfer?.files?.[0]
  if (file) emit('file', file)
}
</script>

<template>
  <label
    class="file-drop"
    :class="{ dragging, busy }"
    @dragenter.prevent="dragging = true"
    @dragover.prevent
    @dragleave.prevent="dragging = false"
    @drop.prevent="onDrop"
  >
    <input
      type="file"
      aria-label="选择题库文件"
      accept=".docx,.doc,.pptx,.ppt,.md,.markdown,.txt,.pdf,.png,.jpg,.jpeg,.webp,.gif,.bmp,.tif,.tiff"
      :disabled="busy"
      @change="onInput"
    />
    <span class="file-drop__icon"><FileUp :size="22" :stroke-width="1.6" aria-hidden="true" /></span>
    <strong>{{ mode === 'material' ? '拖入讲义、笔记或教材章节' : '拖入题库文件' }}</strong>
    <small>或 <u>点击选择文件</u> · Word、PPT、PDF、Markdown、TXT、图片，最大 25MB</small>
  </label>
</template>
