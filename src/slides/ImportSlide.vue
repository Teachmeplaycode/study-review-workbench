<script setup lang="ts">
import { computed, onMounted } from 'vue'
import { ArrowRight, BrainCircuit, Check, Loader2, Minus, Plus, Swords, Trash2, X } from 'lucide-vue-next'
import FileDrop from '../components/FileDrop.vue'
import AiImportSettings from '../components/AiImportSettings.vue'
import MasteryRing from '../components/MasteryRing.vue'
import { useReviewStore } from '../stores/review'
import { READING_WRITING_QUESTION_TYPES, type ImportMode, type QuestionType, type StudySet } from '../types'
import { QUESTION_TYPE_LABELS } from '../services/questions/visualQuestion'

const store = useReviewStore()

const typeOptions: { value: QuestionType; label: string }[] = [
  { value: 'choice', label: '选择' },
  { value: 'true_false', label: '判断' },
  { value: 'blank', label: '填空' },
  { value: 'short', label: '简答' },
  ...READING_WRITING_QUESTION_TYPES.map((value) => ({ value, label: QUESTION_TYPE_LABELS[value] })),
]

const materialMode = computed(() => store.importMode === 'material')
const job = computed(() => store.aiJob)

const stages = computed(() => {
  const labels = materialMode.value || job.value?.mode === 'knowledge'
    ? ['提炼知识点', '构建关系', '按知识点出题']
    : ['识别文件', '整理题目', '本地复核']
  const stage = job.value?.stage ?? ''
  let current = 0
  if (/关系|归纳完成/.test(stage)) current = 1
  if (/出题|复核|整理第/.test(stage)) current = 2
  if (materialMode.value && /整理第/.test(stage)) current = 0
  if (!materialMode.value && /整理/.test(stage)) current = 1
  if (!materialMode.value && /复核/.test(stage)) current = 2
  return labels.map((label, index) => ({ label, state: index < current ? 'done' : index === current ? 'active' : 'todo' }))
})

const recent = computed(() => store.recentSets.slice(0, 5))

function setMode(mode: ImportMode) {
  store.importMode = mode
  if (mode === 'material') store.aiImportEnabled = true
}

function toggleType(type: QuestionType) {
  const types = store.materialOptions.types
  store.materialOptions.types = types.includes(type) ? (types.length > 1 ? types.filter((item) => item !== type) : types) : [...types, type]
}

function stepPerPoint(delta: number) {
  store.materialOptions.perPoint = Math.min(4, Math.max(1, store.materialOptions.perPoint + delta))
}

function summaryLine(set: StudySet) {
  const summary = store.setSummaries[set.id]
  const parts = []
  if (set.knowledge?.length) parts.push(`${set.knowledge.length} 个知识点`)
  parts.push(`${set.questions.length} 题`)
  if (summary?.due) parts.push(`${summary.due} 个待复习`)
  if (summary?.mistakes) parts.push(`${summary.mistakes} 道错题`)
  return parts.join(' · ')
}

function ringValue(set: StudySet) {
  const summary = store.setSummaries[set.id]
  if (!set.knowledge?.length || !summary?.explored) return null
  return summary.sync
}

function updatedText(set: StudySet) {
  const days = Math.floor((Date.now() - set.updatedAt) / 86_400_000)
  if (days <= 0) return '今天'
  if (days === 1) return '昨天'
  return `${days} 天前`
}

async function open(set: StudySet, target: 'auto' | 'recite' | 'practice') {
  await store.loadStudySet(set)
  if (target === 'recite') store.openStation('recite')
  if (target === 'practice') store.openPractice()
}

onMounted(() => {
  void store.loadSetSummaries()
})
</script>

<template>
  <section class="home">
    <div class="home-main">
      <header class="home-intro">
        <h1>把学习资料，<br />变成记得住的知识。</h1>
        <p>上传讲义或笔记，Agent 会整理知识点、出题并安排背诵。每次作答和背诵都会更新你的掌握度。</p>
      </header>

      <section class="composer card" aria-label="上传资料">
        <div class="composer-head">
          <div class="segmented" role="radiogroup" aria-label="资料类型">
            <button type="button" role="radio" :aria-checked="materialMode" :class="{ active: materialMode }" :disabled="store.importing" @click="setMode('material')">学习资料</button>
            <button type="button" role="radio" :aria-checked="!materialMode" :class="{ active: !materialMode }" :disabled="store.importing" @click="setMode('questions')">现成题库</button>
          </div>
          <AiImportSettings />
        </div>

        <div v-if="job && store.importing" class="job" role="status" aria-live="polite">
          <ol class="job-stages">
            <li v-for="stage in stages" :key="stage.label" :class="stage.state">
              <span class="job-mark">
                <Check v-if="stage.state === 'done'" :size="13" />
                <Loader2 v-else-if="stage.state === 'active'" :size="13" class="spin" />
              </span>
              {{ stage.label }}
            </li>
          </ol>
          <p class="job-stage">{{ job.stage }}</p>
          <div class="job-counts">
            <div v-if="materialMode"><strong>{{ job.knowledgeCount ?? 0 }}</strong><span>知识点</span></div>
            <div><strong>{{ job.questionCount }}</strong><span>题目</span></div>
          </div>
          <progress v-if="job.totalBatches" :value="job.completedBatches" :max="job.totalBatches" aria-label="处理进度" />
          <progress v-else aria-label="处理进度" />
          <button type="button" class="btn-ghost" @click="store.cancelAiImport"><X :size="15" /> 取消</button>
        </div>
        <FileDrop v-else :busy="store.importing" :mode="store.importMode" @file="store.importFile" />

        <div v-if="materialMode && !store.importing" class="composer-options">
          <div class="stepper" role="group" aria-label="每个知识点出题数">
            <span>每个知识点出</span>
            <button type="button" aria-label="减少" :disabled="store.materialOptions.perPoint <= 1" @click="stepPerPoint(-1)"><Minus :size="14" /></button>
            <output>{{ store.materialOptions.perPoint }}</output>
            <button type="button" aria-label="增加" :disabled="store.materialOptions.perPoint >= 4" @click="stepPerPoint(1)"><Plus :size="14" /></button>
            <span>道题</span>
          </div>
          <div class="chips" role="group" aria-label="出题题型">
            <button
              v-for="item in typeOptions"
              :key="item.value"
              type="button"
              class="chip"
              :aria-pressed="store.materialOptions.types.includes(item.value)"
              @click="toggleType(item.value)"
            >{{ item.label }}</button>
          </div>
        </div>
        <div v-else-if="!store.importing" class="composer-options">
          <label class="check"><input v-model="store.aiImportEnabled" type="checkbox" /> 用 AI 整理题干、选项和答案</label>
          <label v-if="!store.aiImportEnabled" class="check"><input v-model="store.textOcrEnabled" type="checkbox" /> 为文本生成页图，方便框选</label>
        </div>

        <button v-if="!store.importing && store.aiJob?.status === 'processing'" type="button" class="btn-ghost" @click="store.resumeAiImport()">继续查看上次的处理进度</button>
        <p v-if="store.error" class="error-line" role="alert">{{ store.error }}</p>
      </section>
    </div>

    <aside class="home-side">
      <template v-if="recent.length">
        <header class="side-head">
          <h2>继续学习</h2>
          <button type="button" class="btn-ghost danger" title="删除全部资料和记录" @click="store.clearRecentSets"><Trash2 :size="14" /> 清空</button>
        </header>
        <ul class="set-list">
          <li v-for="set in recent" :key="set.id" class="set-card card" :class="{ current: store.currentSet?.id === set.id }">
            <button type="button" class="set-card__main" :disabled="store.importing" @click="open(set, 'auto')">
              <MasteryRing :value="ringValue(set)" :size="56" />
              <span class="set-card__text">
                <strong>{{ set.title }}</strong>
                <small>{{ summaryLine(set) }}</small>
                <small class="muted">{{ updatedText(set) }}更新</small>
              </span>
              <ArrowRight :size="18" class="set-card__go" aria-hidden="true" />
            </button>
            <div class="set-card__actions">
              <button v-if="set.knowledge?.length" type="button" class="btn-ghost" :disabled="store.importing" @click="open(set, 'recite')">
                <BrainCircuit :size="15" /> 背诵<span v-if="store.setSummaries[set.id]?.due" class="badge">{{ store.setSummaries[set.id].due }}</span>
              </button>
              <button type="button" class="btn-ghost" :disabled="store.importing || !set.questions.length" @click="open(set, 'practice')"><Swords :size="15" /> 练习</button>
            </div>
          </li>
        </ul>
      </template>

      <template v-else>
        <header class="side-head"><h2>上传后你会得到</h2></header>
        <ol class="preview-steps">
          <li class="card">
            <span class="step-index">1</span>
            <div>
              <strong>知识点</strong>
              <p class="preview-sample"><b>归一化</b> 把特征线性缩放到 [0,1]，对异常值敏感。</p>
            </div>
          </li>
          <li class="card">
            <span class="step-index">2</span>
            <div>
              <strong>按知识点出的题</strong>
              <p class="preview-sample">归一化依赖最大值和最小值，因此对 <u>　异常值　</u> 很敏感。</p>
            </div>
          </li>
          <li class="card">
            <span class="step-index">3</span>
            <div>
              <strong>掌握度与复习安排</strong>
              <p class="preview-sample preview-sample--row"><MasteryRing :value="0.62" :size="40" :stroke="4" /> 下次背诵：3 天后</p>
            </div>
          </li>
        </ol>
      </template>
    </aside>
  </section>
</template>
