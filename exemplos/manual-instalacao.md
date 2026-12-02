# Manual de Instalação do NexoERP 5.2

> Documento de exemplo (fictício) para testar o RAG.

## Requisitos

### Servidor

- Windows Server 2019 ou superior, ou Ubuntu 22.04 LTS.
- 8 GB de RAM (16 GB recomendados para mais de 20 usuários).
- PostgreSQL 15 ou superior, com o banco criado em UTF-8.
- Porta 8443 liberada no firewall para os terminais.

### Estações de trabalho

- Windows 10 ou 11 (64 bits).
- Resolução mínima de 1366x768.
- Certificado digital A1 instalado no repositório do usuário, para emissão de notas fiscais.

## Instalação do servidor

1. Baixe o instalador `nexo-server-5.2.exe` na Área do Cliente.
2. Execute como administrador e escolha **Instalação completa**.
3. Informe a string de conexão do PostgreSQL quando solicitado.
4. Ao final, rode a verificação:

```powershell
nexo-setup --verificar
```

Se a verificação indicar `E-3001`, o serviço do PostgreSQL não está acessível: confira host, porta e credenciais.

## Instalação das estações

1. Acesse `https://<servidor>:8443/instalar` pelo navegador da estação.
2. Baixe e execute o `nexo-client.msi`.
3. No primeiro acesso, informe o endereço do servidor e o código da empresa.

## Atualização de versão

Antes de atualizar, faça backup do banco com `nexo-backup --completo`. A atualização é feita apenas no servidor;
as estações recebem a nova versão automaticamente no próximo login. Não é possível pular versões principais:
para ir da 4.x para a 5.2 é obrigatório passar pela 5.0.
