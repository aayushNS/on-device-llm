import 'dart:async';
import 'dart:developer';
import 'dart:io';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:llama_cpp_dart/llama_cpp_dart.dart';
import 'package:path/path.dart' as p;
import 'package:path_provider/path_provider.dart';

void main() {
  runApp(const TabletLlmApp());
}

class TabletLlmApp extends StatelessWidget {
  const TabletLlmApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'NSD-ET1095A-on-device-LLM',
      theme: ThemeData(
        useMaterial3: true,
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.deepPurple),
      ),
      home: const ChatHomePage(),
    );
  }
}

enum ChatRole {
  user,
  assistant,
  system,
}

enum ChatTemplate {
  chatml,
  gemma,
}

class ChatMessage {
  const ChatMessage({
    required this.role,
    required this.text,
  });

  final ChatRole role;
  final String text;
}

/// Token-accurate sliding window that pins the system prompt and trims oldest
/// non-system turns until the serialized prompt fits within the context budget.
class ChatMemory {
  ChatMemory({
    required this.parent,
    required this.nCtx,
    required this.responseReserve,
    required ChatTemplate template,
    required String systemPrompt,
  })  : _template = template,
        _systemPrompt = systemPrompt {
    _buffer.add(ChatMessage(role: ChatRole.system, text: systemPrompt));
  }

  final LlamaParent parent;
  final int nCtx;
  final int responseReserve;
  ChatTemplate _template;
  final String _systemPrompt;
  final List<ChatMessage> _buffer = [];

  set template(ChatTemplate value) {
    _template = value;
  }

  Future<String> addMessage(ChatMessage message) async {
    _buffer.add(message);
    await _trimToFit();
    return _buildPrompt();
  }

  void reset() {
    _buffer
      ..clear()
      ..add(ChatMessage(role: ChatRole.system, text: _systemPrompt));
  }

  Future<void> _trimToFit() async {
    while (true) {
      final prompt = _buildPrompt();
      final tokens = await parent.tokenize(prompt, addBos: true);
      if (tokens.length <= nCtx - responseReserve) return;
      if (_buffer.length <= 2) {
        throw StateError('Prompt exceeds available context window.');
      }
      // Remove the oldest non-system turn (user + assistant if present).
      final removed = _buffer.removeAt(1);
      if (removed.role == ChatRole.user &&
          _buffer.length > 1 &&
          _buffer[1].role == ChatRole.assistant) {
        _buffer.removeAt(1);
      }
    }
  }

  String _buildPrompt() {
    final b = StringBuffer();

    if (_template == ChatTemplate.gemma) {
      for (final msg in _buffer) {
        switch (msg.role) {
          case ChatRole.system:
            b.writeln('<start_of_turn>user');
            b.writeln('System instruction: ${msg.text}');
            b.writeln('<end_of_turn>');
            break;
          case ChatRole.user:
            b.writeln('<start_of_turn>user');
            b.writeln(msg.text);
            b.writeln('<end_of_turn>');
            break;
          case ChatRole.assistant:
            b.writeln('<start_of_turn>model');
            b.writeln(msg.text);
            b.writeln('<end_of_turn>');
            break;
        }
      }
      b.writeln('<start_of_turn>model');
      return b.toString();
    }

    // ChatML with start-of-text marker, per LFM2.5 card.
    b.writeln('<|startoftext|>');
    for (final msg in _buffer) {
      switch (msg.role) {
        case ChatRole.system:
          b.writeln('<|im_start|>system');
          b.writeln(msg.text);
          b.writeln('<|im_end|>');
          break;
        case ChatRole.user:
          b.writeln('<|im_start|>user');
          b.writeln(msg.text);
          b.writeln('<|im_end|>');
          break;
        case ChatRole.assistant:
          b.writeln('<|im_start|>assistant');
          b.writeln(msg.text);
          b.writeln('<|im_end|>');
          break;
      }
    }
    b.writeln('<|im_start|>assistant');
    return b.toString();
  }

  List<String> stopStrings() {
    if (_template == ChatTemplate.gemma) {
      return const ['<start_of_turn>user'];
    }
    return const ['<|im_start|>user'];
  }
}

class MessageBubble extends StatelessWidget {
  const MessageBubble({
    super.key,
    required this.message,
    this.isStreaming = false,
  });

  final ChatMessage message;
  final bool isStreaming;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final scheme = theme.colorScheme;
    final maxWidth = MediaQuery.sizeOf(context).width * 0.74;

    final isUser = message.role == ChatRole.user;
    final isAssistant = message.role == ChatRole.assistant;
    final isSystem = message.role == ChatRole.system;

    final alignment = isUser
        ? Alignment.centerRight
        : isSystem
            ? Alignment.center
            : Alignment.centerLeft;
    final crossAxisAlignment = isUser
        ? CrossAxisAlignment.end
        : isSystem
            ? CrossAxisAlignment.center
            : CrossAxisAlignment.start;

    final backgroundColor = isUser
        ? scheme.primaryContainer
        : isAssistant
            ? scheme.surfaceVariant
            : scheme.errorContainer;
    final foregroundColor = isUser
        ? scheme.onPrimaryContainer
        : isAssistant
            ? scheme.onSurfaceVariant
            : scheme.onErrorContainer;

    final label = isUser
        ? 'You'
        : isAssistant
            ? (isStreaming ? 'Assistant (typing)' : 'Assistant')
            : null;

    final bubbleRadius = isSystem
        ? BorderRadius.circular(16)
        : BorderRadius.only(
            topLeft: const Radius.circular(18),
            topRight: const Radius.circular(18),
            bottomLeft: isUser
                ? const Radius.circular(18)
                : const Radius.circular(6),
            bottomRight: isUser
                ? const Radius.circular(6)
                : const Radius.circular(18),
          );

    return Align(
      alignment: alignment,
      child: ConstrainedBox(
        constraints: BoxConstraints(maxWidth: maxWidth),
        child: Padding(
          padding: const EdgeInsets.symmetric(vertical: 6),
          child: Column(
            crossAxisAlignment: crossAxisAlignment,
            children: [
              if (label != null)
                Padding(
                  padding: const EdgeInsets.only(bottom: 4),
                  child: Text(
                    label,
                    style: theme.textTheme.labelSmall?.copyWith(
                      color: foregroundColor.withOpacity(0.7),
                    ),
                  ),
                ),
              DecoratedBox(
                decoration: BoxDecoration(
                  color: backgroundColor,
                  borderRadius: bubbleRadius,
                ),
                child: Padding(
                  padding: const EdgeInsets.symmetric(
                    vertical: 10,
                    horizontal: 12,
                  ),
                  child: Text(
                    message.text,
                    style: theme.textTheme.bodyMedium?.copyWith(
                      color: foregroundColor,
                      height: 1.4,
                      fontStyle:
                          isStreaming ? FontStyle.italic : FontStyle.normal,
                    ),
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class ChatHomePage extends StatefulWidget {
  const ChatHomePage({super.key});

  @override
  State<ChatHomePage> createState() => _ChatHomePageState();
}

class _ChatHomePageState extends State<ChatHomePage> {
  final List<ChatMessage> _messages = [];
  final TextEditingController _promptController = TextEditingController();
  final ScrollController _scrollController = ScrollController();
  static const _systemPrompt = 'You are a helpful assistant.';

  LlamaParent? _llama;
  StreamSubscription<String>? _tokenSub;
  StreamSubscription<CompletionEvent>? _completionSub;

  String? _modelPath;
  String _status = 'Choose a GGUF model to load.';
  bool _loading = false;
  bool _ready = false;
  bool _generating = false;
  ChatTemplate _template = ChatTemplate.chatml;

  final StringBuffer _currentResponse = StringBuffer();
  ChatMemory? _memory;
  List<String> _stopStrings = const [];

  bool get _isGemmaModel {
    final name = _modelPath?.toLowerCase() ?? '';
    return name.contains('gemma');
  }

  @override
  void dispose() {
    _promptController.dispose();
    _scrollController.dispose();
    _tokenSub?.cancel();
    _completionSub?.cancel();
    _llama?.dispose();
    super.dispose();
  }

  // =========================
  // PICK MODEL
  // =========================

  Future<void> _pickModel() async {
    final result = await FilePicker.platform.pickFiles(
      type: FileType.custom,
      allowedExtensions: ['gguf'],
    );
    if (result == null || result.files.isEmpty) return;

    final picked = result.files.first;
    final dir = await getApplicationDocumentsDirectory();
    final dest = File(p.join(dir.path, picked.name));

    if (picked.path != null) {
      await File(picked.path!).copy(dest.path);
    } else if (picked.bytes != null) {
      await dest.writeAsBytes(picked.bytes!);
    }

    setState(() {
      _modelPath = dest.path;
      _status = 'Model selected: ${p.basename(dest.path)}';
    });
  }

  // =========================
  // LOAD MODEL
  // =========================

  Future<void> _loadModel() async {
    if (_modelPath == null || _loading) return;

    setState(() {
      _loading = true;
      _status = 'Loading model...';
    });

    final modelLower = _modelPath!.toLowerCase();
    _template = modelLower.contains('gemma')
        ? ChatTemplate.gemma
        : ChatTemplate.chatml;
    _stopStrings = _template == ChatTemplate.gemma
        ? const ['<start_of_turn>user']
        : const ['<|im_start|>user'];

    final contextParams = ContextParams()
      ..nCtx = 2048
      ..nPredict = 1024
      ..nBatch = 2048
      ..nUbatch = 64
      ..nThreads = 4
      ..nThreadsBatch = 4;

    final samplerParams = SamplerParams()
      ..temp = 0.6
      ..topK = 40
      ..topP = 0.9
      ..penaltyRepeat = 1.15;

    final modelParams = ModelParams()
      ..mainGpu = -1
      ..nGpuLayers = 0
      ..useMemorymap = true
      ..useMemoryLock = false;

    final load = LlamaLoad(
      path: _modelPath!,
      modelParams: modelParams,
      contextParams: contextParams,
      samplingParams: samplerParams,
      verbose: true,
    );

    final parent = LlamaParent(load);

    try {
      await parent.init();

      _tokenSub?.cancel();
      _completionSub?.cancel();

      _tokenSub = parent.stream.listen((token) {
        _currentResponse.write(token);
        setState(() {});
        _scrollToBottom();
      });

      _completionSub = parent.completions.listen((event) async {
        if (event.success) {
          final text = _currentResponse.toString().trim();
          _messages.add(
            ChatMessage(role: ChatRole.assistant, text: text),
          );
          if (_memory != null) {
            try {
              await _memory!.addMessage(
                ChatMessage(role: ChatRole.assistant, text: text),
              );
            } catch (e) {
              _messages.add(
                ChatMessage(
                  role: ChatRole.system,
                  text: 'Context error while adding reply: $e',
                ),
              );
            }
          }
        } else {
          _messages.add(
            ChatMessage(
              role: ChatRole.system,
              text: 'Error: ${event.errorDetails}',
            ),
          );
        }

        _currentResponse.clear();
        setState(() => _generating = false);
      });

      _llama?.dispose();
      _llama = parent;

      setState(() {
        _ready = true;
        _status = 'Model ready.';
        _messages.clear();
        _currentResponse.clear();
        _memory = ChatMemory(
          parent: parent,
          nCtx: contextParams.nCtx,
          responseReserve: 256,
          template: _template,
          systemPrompt: _systemPrompt,
        );
      });
    } catch (e, st) {
      log('$e\n$st');
      setState(() => _status = 'Failed to load model');
    } finally {
      setState(() => _loading = false);
    }
  }

  // =========================
  // CHAT PROMPT (ChatML)
  // =========================

  // =========================
  // SEND PROMPT
  // =========================

  Future<void> _sendPrompt() async {
    final input = _promptController.text.trim();
    if (input.isEmpty || !_ready || _generating || _llama == null || _memory == null) return;

    setState(() {
      _generating = true;
      _messages.add(ChatMessage(role: ChatRole.user, text: input));
      _promptController.clear();
      _currentResponse.clear();
    });

    try {
      final prompt = await _memory!.addMessage(
        ChatMessage(role: ChatRole.user, text: input),
      );
      await _llama!.sendPrompt(prompt);
    } catch (e) {
      setState(() {
        _generating = false;
        _messages.add(
          ChatMessage(
            role: ChatRole.system,
            text: 'Context error: $e',
          ),
        );
      });
    }
  }

  // =========================
  // UI
  // =========================

  void _scrollToBottom() {
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scrollController.hasClients) {
        _scrollController.jumpTo(
          _scrollController.position.maxScrollExtent,
        );
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('NSD-ET1095A-on-device-LLM'),
        actions: [
          if (_ready)
            IconButton(
              icon: const Icon(Icons.clear),
              onPressed: () {
                setState(() {
                  _messages.clear();
                  _currentResponse.clear();
                  _memory?.reset();
                  _memory?.template = _template;
                });
              },
            ),
        ],
      ),
      body: Column(
        children: [
          ListTile(
            title: Text(_status),
            subtitle: Text(_modelPath ?? 'No model selected'),
            trailing: ElevatedButton(
              onPressed: _pickModel,
              child: const Text('Pick GGUF'),
            ),
          ),
          Padding(
            padding: const EdgeInsets.symmetric(horizontal: 16),
            child: ElevatedButton(
              onPressed: _loading ? null : _loadModel,
              child: _loading
                  ? const CircularProgressIndicator()
                  : const Text('Load model'),
            ),
          ),
          const Divider(),
          Expanded(
            child: ListView(
              controller: _scrollController,
              padding: const EdgeInsets.all(16),
              children: [
                for (final message in _messages)
                  MessageBubble(message: message),
                if (_currentResponse.isNotEmpty)
                  MessageBubble(
                    message: ChatMessage(
                      role: ChatRole.assistant,
                      text: _currentResponse.toString(),
                    ),
                    isStreaming: true,
                  ),
              ],
            ),
          ),
          Padding(
            padding: const EdgeInsets.all(16),
            child: Row(
              children: [
                Expanded(
                  child: TextField(
                    controller: _promptController,
                    enabled: _ready && !_generating,
                    decoration: const InputDecoration(
                      hintText: 'Enter prompt...',
                      border: OutlineInputBorder(),
                    ),
                    onSubmitted: (_) => _sendPrompt(),
                  ),
                ),
                const SizedBox(width: 12),
                ElevatedButton(
                  onPressed: _ready && !_generating ? _sendPrompt : null,
                  child: const Text('Send'),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}
